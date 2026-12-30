"""
Self-play training for the Splendor bots: TD(lambda) on afterstate values, 2-4 players.

    python -m rl.train --run main --minutes 60
    python -m rl.train --run main --minutes 30 --resume

Every seat is played by the current network. When a game ends, each position a seat chose is
trained towards a blend of the result and the network's own later estimates.

Written to rl/runs/<run>/ :
    log.csv         one row per evaluation: losses, calibration, game length, win rates
    curves.png      the same as charts
    latest.pt       full checkpoint (weights, optimiser, counters) for --resume
    snap_*.npz      playable snapshots, the source of the difficulty levels
    STOPPED.txt     why a run was killed, if a health check failed
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from numba import njit, set_num_threads

from rl import core as C

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
EARLY = (100, 200, 400, 800, 1600)     # extra evaluations, in training steps, to catch the first things learned
ROUND_CAP = 60          # rounds before a game is abandoned and scored as a loss for everyone


class Net(nn.Module):
    def __init__(self, hidden=(256, 128)):
        super().__init__()
        self.register_buffer("scale", torch.from_numpy(C.feature_scale()))
        sizes, layers = (C.N_FEATURES, *hidden), []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*layers, nn.Linear(sizes[-1], 1))
        nn.init.zeros_(self.body[-1].weight)

    def forward(self, x):
        return self.body(x.float() * self.scale).squeeze(-1)


def save_npz(net, path, **info):
    """Weights for playing: the bots need only NumPy."""
    layers = [m for m in net.body if isinstance(m, nn.Linear)]
    arrays = {"scale": net.scale.cpu().numpy()}
    for i, m in enumerate(layers):
        arrays[f"w{i}"], arrays[f"b{i}"] = m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()
    np.savez_compressed(path, info=json.dumps(info), **arrays)


def load_npz(path, device="cpu"):
    d = np.load(path)
    n = sum(k.startswith("w") for k in d.files)
    net = Net(tuple(d[f"w{i}"].shape[0] for i in range(n - 1))).to(device)
    with torch.no_grad():
        for i, m in enumerate(m for m in net.body if isinstance(m, nn.Linear)):
            m.weight.copy_(torch.from_numpy(d[f"w{i}"]))
            m.bias.copy_(torch.from_numpy(d[f"b{i}"]))
    return net


# ------------------------ compiled helpers ------------------------

@njit(cache=True)
def compact(X, count, need, out):
    m = 0
    for b in range(len(count)):
        if need[b]:
            for i in range(count[b]):
                out[m] = X[b, i]
                m += 1
    return m


@njit(cache=True)
def choose(count, need, v, T, eps, pick, best):
    """Highest-valued move per game, or a random one with probability eps. Returns via pick/best."""
    m = 0
    for b in range(len(count)):
        if not need[b]:
            continue
        hi, at = -1e9, 0
        for i in range(count[b]):
            x = T[b, i] if T[b, i] >= 0 else v[m]
            m += 1
            if x > hi:
                hi, at = x, i
        best[b], pick[b] = hi, at
        if eps > 0 and np.random.random() < eps:
            pick[b] = np.random.randint(0, count[b])


@njit(cache=True)
def step(S, deck, n_of, X, acts, pick, best, tables, tx, tv, tlen, rec, cap, lam, rx, ry, rpos, stats):
    """Record and play one move per game; finished games are scored into the replay buffer and redealt."""
    cost, gem, pts, nreq = tables
    size = len(ry)
    for b in range(len(S)):
        p, i = S[b, C.ACT], pick[b]
        if rec[b]:
            t = tlen[b, p]
            tx[b, p, t] = X[b, i]
            tv[b, p, t] = best[b]
            tlen[b, p] = t + 1
        C.advance(S[b], deck[b], acts[b, i], cost, gem, pts, nreq)
        n = S[b, C.N]
        capped = not S[b, C.OVER] and S[b, C.TURN] >= cap * n
        if S[b, C.OVER] or capped:
            for q in range(n):
                res = 0.0 if capped else C.result(S[b], q)
                g = res
                for t in range(tlen[b, q] - 1, -1, -1):
                    rx[rpos % size] = tx[b, q, t]
                    ry[rpos % size] = g
                    rpos += 1
                    stats[3] += (tv[b, q, t] - res) ** 2
                    stats[4] += tv[b, q, t] - res
                    stats[5] += 1
                    g = (1 - lam) * tv[b, q, t] + lam * g
                tlen[b, q] = 0
            stats[0] += 1
            stats[1] += S[b, C.TURN] / n
            stats[2] += capped
            C.deal(S[b], deck[b], n_of[b])
    return rpos


@njit(cache=True)
def step_eval(S, deck, active, acts, pick, tables, share, who, cap):
    cost, gem, pts, nreq = tables
    for b in range(len(S)):
        if not active[b]:
            continue
        C.advance(S[b], deck[b], acts[b, pick[b]], cost, gem, pts, nreq)
        if S[b, C.OVER] or S[b, C.TURN] >= cap * S[b, C.N]:
            active[b] = False
            share[b] = 0.0 if not S[b, C.OVER] else C.result(S[b], who[b])


class Arena:
    """Plays many games at once between two players: networks, or None for the hand-written bot."""

    def __init__(self, tables, device):
        self.tables, self.device = tables, device

    def match(self, a, b, n, games, ban=None):
        """
        Average win share of one `a` seated among `b`s, over all seats. Even strength gives 1/n.
        ban(S, acts) may mark moves `a` must avoid whenever it has another choice.
        """
        S, deck = np.zeros((games, C.SIZE), np.int64), np.zeros((games, 3, 40), np.int64)
        for i in range(games):
            C.deal(S[i], deck[i], n)
        who = (S[:, C.START] + np.arange(games)) % n            # equal turns going first, second...
        active, share = np.ones(games, np.bool_), np.zeros(games)
        X = np.zeros((games, C.N_ACTIONS, C.N_FEATURES), np.uint8)
        H, T = np.zeros((games, C.N_ACTIONS)), np.zeros((games, C.N_ACTIONS))
        acts, count = np.zeros((games, C.N_ACTIONS), np.int64), np.zeros(games, np.int64)
        out = np.zeros((games * C.N_ACTIONS, C.N_FEATURES), np.uint8)
        pick, best = np.zeros(games, np.int64), np.zeros(games)
        while active.any():
            is_a = S[:, C.ACT] == who
            want_h = (is_a & (a is None)) | (~is_a & (b is None))
            C.expand(S, active, *self.tables, X, H, T, acts, count, want_h)
            for net, mask in ((a, is_a), (b, ~is_a)):
                need = active & mask
                if not need.any():
                    continue
                if net is None:
                    v = np.concatenate([H[i, :count[i]] for i in np.flatnonzero(need)])
                    choose(count, need, v, np.where(T > 0, 1e6, -1.0), 0.0, pick, best)
                else:
                    m = compact(X, count, need, out)
                    v = values(net, out[:m], self.device)
                    if ban is not None and mask is is_a:
                        rows = np.flatnonzero(need)
                        owner = np.repeat(rows, count[rows])
                        at = np.concatenate([np.arange(k) for k in count[rows]])
                        v = v - 5.0 * (ban(S[owner], acts[owner, at]) & (T[owner, at] < 0))
                    choose(count, need, v, T, 0.0, pick, best)
            step_eval(S, deck, active, acts, pick, self.tables, share, who, ROUND_CAP)
        return share.mean()


@torch.no_grad()
def values(net, x, device):
    return torch.sigmoid(net(torch.from_numpy(x).to(device, non_blocking=True))).cpu().numpy().astype(np.float64)


# ------------------------ health checks ------------------------

def unhealthy(rows):
    """A reason to kill the run, judged from the log so far, or None."""
    r = rows[-1]
    if not np.isfinite(r["loss"]):
        return "loss is not finite"
    if r["games"] > 60_000:
        if r["capped"] > .15:
            return f"{r['capped']:.0%} of games never finish"
        if abs(r["bias"]) > .08:
            return f"values are off by {r['bias']:+.2f} on average"
        if r["vs_rules_2p"] < .15:
            return f"only {r['vs_rules_2p']:.0%} against the rule bot after {r['games']} games"
    score = [(x["vs_rules_2p"] + x["vs_rules_3p"] + x["vs_rules_4p"]) / 3 for x in rows]
    if len(score) > 5 and max(score[-3:]) < max(score) - .10:
        return f"win rate collapsed: {max(score):.0%} at best, {score[-1]:.0%} now"
    return None


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    x = [r["games"] / 1000 for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for key, label in (("loss", "training loss"), ("floor", "lowest possible")):
        ax[0, 0].plot(x, [r[key] for r in rows], label=label)
    ax[0, 1].plot(x, [r["brier"] for r in rows], label="error predicting the winner")
    for n in (2, 3, 4):
        ax[1, 0].plot(x, [r[f"vs_rules_{n}p"] for r in rows], label=f"vs rule bot, {n} players (even = {1 / n:.2f})")
    ax[1, 0].plot(x, [r["vs_past"] for r in rows], "--", label="vs snapshot from 4 evals ago (even = 0.50)")
    ax[1, 1].plot(x, [r["rounds"] for r in rows], label="rounds per game")
    for a in ax.flat:
        a.legend(fontsize=8)
        a.grid(alpha=.3)
        a.set_xlabel("thousand games")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------ training ------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--exploit", metavar="SNAPSHOT", help="instead of self-play, learn only to beat this frozen network")
    ap.add_argument("--init", metavar="SNAPSHOT", help="start from these weights")
    ap.add_argument("--games", type=int, default=768, help="games played at once")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-end", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--eps", type=float, default=0.04)
    ap.add_argument("--eps-end", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--replay", type=int, default=400_000)
    ap.add_argument("--eval-every", type=float, default=2.5, help="minutes")
    ap.add_argument("--eval-games", type=int, default=600)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if sys.platform == "win32":         # stay out of the way of whatever else is running
        import ctypes
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
    set_num_threads(args.threads)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    C.seed_rng(args.seed)

    out = os.path.join(RUNS, args.run)
    latest, log = os.path.join(out, "latest.pt"), os.path.join(out, "log.csv")
    if os.path.exists(latest) and not args.resume:
        sys.exit(f"{out} already holds a run. Use --resume, or another --run name.")
    os.makedirs(out, exist_ok=True)

    dev, tables = torch.device(args.device), C.load_tables()
    net = load_npz(args.init, dev) if args.init else Net(args.hidden).to(dev)
    ema = Net(args.hidden).to(dev)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    games = steps = 0
    spent, rows = 0.0, []
    if args.resume:
        ck = torch.load(latest, map_location=dev)
        net.load_state_dict(ck["net"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        games, steps, spent = ck["games"], ck["steps"], ck["minutes"]
        with open(log, newline="") as f:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        C.seed_rng(args.seed + steps)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    B = args.games
    n_of = np.array([2, 2, 3, 4])[np.arange(B) % 4]              # half the games are two-player
    S, deck = np.zeros((B, C.SIZE), np.int64), np.zeros((B, 3, 40), np.int64)
    for b in range(B):
        C.deal(S[b], deck[b], n_of[b])
    X = np.zeros((B, C.N_ACTIONS, C.N_FEATURES), np.uint8)
    H, T = np.zeros((B, C.N_ACTIONS)), np.zeros((B, C.N_ACTIONS))
    acts, count = np.zeros((B, C.N_ACTIONS), np.int64), np.zeros(B, np.int64)
    flat = np.zeros((B * C.N_ACTIONS, C.N_FEATURES), np.uint8)
    pick, best, every, none = np.zeros(B, np.int64), np.zeros(B), np.ones(B, np.bool_), np.zeros(B, np.bool_)
    tx = np.zeros((B, 4, ROUND_CAP + 1, C.N_FEATURES), np.uint8)
    tv = np.zeros((B, 4, ROUND_CAP + 1))
    tlen = np.zeros((B, 4), np.int64)
    rx, ry, rpos = np.zeros((args.replay, C.N_FEATURES), np.uint8), np.zeros(args.replay, np.float32), 0
    rng, arena = np.random.default_rng(args.seed + steps), Arena(tables, dev)
    bce = nn.BCEWithLogitsLoss()
    frozen = load_npz(args.exploit, dev) if args.exploit else None
    seat = np.arange(B) // 4                                    # the learner's chair when exploiting

    def progress():
        return min(1.0, (time.time() - t0) / 60 / args.minutes)

    def lerp(a, b):
        return a * (b / a) ** progress()

    t0 = last_eval = time.time()
    stats, losses, floors, moves = np.zeros(6), [], [], 0
    print(f"{args.run}: {sum(p.numel() for p in net.parameters()):,} weights on {dev}, {B} games at once", flush=True)

    while True:
        # play one move in every game
        C.expand(S, every, *tables, X, H, T, acts, count, none)
        mine = every if frozen is None else S[:, C.ACT] == seat % S[:, C.N]
        for player, who, eps in ((net, mine, lerp(args.eps, args.eps_end)), (frozen, ~mine, 0.0)):
            if who.any():
                m = compact(X, count, who, flat)
                choose(count, who, values(player, flat[:m], dev), T, 0.0, pick, best)
                if player is net:
                    # Double estimation: the live network picked the move, but the value learned from is
                    # the slow average's. Learning from the picker's own maximum breeds overconfidence.
                    g = np.flatnonzero(who)
                    second = values(ema, X[g, pick[g]], dev)
                    exact = T[g, pick[g]]
                    best[g] = np.where(exact >= 0, exact, second)
                    wander = g[rng.random(len(g)) < eps]
                    pick[wander] = (rng.random(len(wander)) * count[wander]).astype(np.int64)
        rpos = step(S, deck, n_of, X, acts, pick, best, tables, tx, tv, tlen, mine, ROUND_CAP, args.lam, rx, ry, rpos, stats)
        moves += B

        # learn from the replay buffer
        filled = min(rpos, args.replay)
        if filled >= 20_000:
            for group in opt.param_groups:
                group["lr"] = lerp(args.lr, args.lr_end)
            idx = rng.integers(0, filled, args.batch)
            y = torch.from_numpy(ry[idx]).to(dev)
            loss = bce(net(torch.from_numpy(rx[idx]).to(dev)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            steps += 1
            with torch.no_grad():
                for e, w in zip(ema.parameters(), net.parameters()):
                    e.lerp_(w, .002 if steps > 1000 else .02)
            if steps % 20 == 0:
                losses.append(loss.item())
                yc = y.clamp(1e-6, 1 - 1e-6)
                floors.append(-(yc * yc.log() + (1 - yc) * (1 - yc).log()).mean().item())

        done = progress() >= 1
        early = len(rows) < len(EARLY) and not args.exploit
        if not done and (steps < EARLY[len(rows)] if early else time.time() - last_eval < args.eval_every * 60):
            continue
        if not losses or stats[0] == 0:
            if done:
                break
            continue

        # evaluate, log, snapshot, check health
        rate = moves / (time.time() - last_eval)
        games += int(stats[0])
        minutes = spent + (time.time() - t0) / 60
        snaps = sorted(glob.glob(os.path.join(out, "snap_*.npz")))
        row = {"minutes": round(minutes, 2), "games": games, "steps": steps,
               "loss": np.mean(losses), "floor": np.mean(floors),
               "brier": stats[3] / stats[5], "bias": stats[4] / stats[5],
               "rounds": stats[1] / stats[0], "capped": stats[2] / stats[0],
               "moves_per_s": round(rate)}
        for n in (2, 3, 4):
            row[f"vs_rules_{n}p"] = arena.match(ema, None, n, args.eval_games)
        rival = frozen or (load_npz(snaps[max(0, len(snaps) - 4)], dev) if snaps else ema)
        row["vs_past"] = arena.match(ema, rival, 2, args.eval_games)
        rows.append(row)
        new = not os.path.exists(log)
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, row.keys())
            if new:
                w.writeheader()
            w.writerow(row)
        save_npz(ema, os.path.join(out, f"snap_{len(rows):04d}.npz"), games=games, run=args.run)
        torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "games": games, "steps": steps, "minutes": minutes}, latest + ".tmp")
        os.replace(latest + ".tmp", latest)
        plot(rows, os.path.join(out, "curves.png"))
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        why = None if args.exploit else unhealthy(rows)
        if why:
            with open(os.path.join(out, "STOPPED.txt"), "w") as f:
                f.write(why + "\n")
            sys.exit("STOPPED: " + why)
        if done:
            break
        stats[:], losses, floors, moves, last_eval = 0, [], [], 0, time.time()
    print("finished", flush=True)


if __name__ == "__main__":
    main()
