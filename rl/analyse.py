"""
What did training actually produce?   python -m rl.analyse <run> [games]

Replays snapshots from a run against themselves, each other and the rule bot, and measures
strength, calibration, habits and playing style. Writes rl/runs/<run>/analysis.json + charts.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from numba import set_num_threads

from rl import core as C
from rl.train import ROUND_CAP, RUNS, Arena, choose, compact, load_npz, step_eval, values

STATS = ["take3", "take2", "buy", "reserve", "buy1", "buy2", "buy3", "buy_reserved", "returned", "nobles",
         "gold_spent", "first_buy", "declined_win", "no_gold_reserve", "hoard_turns", "turns"]
K = {k: i for i, k in enumerate(STATS)}


def self_play(nets, n, games, tables, dev):
    """
    Games between copies of nets (seat s uses nets[s % len]). Returns per-seat stats,
    final cards / points / reserves held / win share, and (predicted, actual) pairs.
    """
    cost, gem, pts, nreq = tables
    level = np.repeat([1, 2, 3], [40, 30, 20])
    S, deck = np.zeros((games, C.SIZE), np.int64), np.zeros((games, 3, 40), np.int64)
    for i in range(games):
        C.deal(S[i], deck[i], n)
    active, share = np.ones(games, np.bool_), np.zeros(games)
    X = np.zeros((games, C.N_ACTIONS, C.N_FEATURES), np.uint8)
    H, T = np.zeros((games, C.N_ACTIONS)), np.zeros((games, C.N_ACTIONS))
    acts, count, none = np.zeros((games, C.N_ACTIONS), np.int64), np.zeros(games, np.int64), np.zeros(games, np.bool_)
    out = np.zeros((games * C.N_ACTIONS, C.N_FEATURES), np.uint8)
    pick, best = np.zeros(games, np.int64), np.zeros(games)
    st, preds = np.zeros((games, n, len(STATS))), []
    st[:, :, K["first_buy"]] = np.nan
    g_all, zero = np.arange(games), np.zeros(games, np.int64)
    while active.any():
        C.expand(S, active, *tables, X, H, T, acts, count, none)
        for j, net in enumerate(nets):
            need = active & (S[:, C.ACT] % len(nets) == j)
            if need.any():
                m = compact(X, count, need, out)
                choose(count, need, values(net, out[:m], dev), T, 0.0, pick, best)
        g = g_all[active]
        before, me, a = S[g].copy(), S[g, C.ACT].copy(), acts[g, pick[g]]
        base = C.PL + me * C.PSIZE
        r = np.arange(len(g))
        rnd = before[:, C.TURN] // n
        preds.append(np.stack([g, me, best[g], rnd], 1))
        step_eval(S, deck, active, acts, pick, tables, share, zero, ROUND_CAP)
        after = S[g]
        toks = lambda s: s[r[:, None], base[:, None] + np.arange(6)]
        take3, take2 = a < 10, (a >= 10) & (a < 15)
        table, held, res = (a >= 15) & (a < 27), (a >= 27) & (a < 30), (a >= 30) & (a < 42)
        buy = table | held
        card = np.where(table, before[r, C.TAB + np.clip(a - 15, 0, 11)], before[r, base + C.RES + np.clip(a - 27, 0, 2)])
        gained = np.where(take3, 3, np.where(take2, 2, np.where(res, before[:, 5] > 0, 0)))

        def add(key, v):
            st[g, me, K[key]] += v
        add("take3", take3), add("take2", take2), add("buy", buy), add("reserve", res), add("turns", 1)
        for lv in (1, 2, 3):
            add(f"buy{lv}", buy & (level[card] == lv))
        add("buy_reserved", held)
        add("returned", np.where(buy, 0, toks(before).sum(1) + gained - toks(after).sum(1)))
        add("gold_spent", np.where(buy, toks(before)[:, 5] - toks(after)[:, 5], 0))
        dp = after[r, base + C.PTS] - before[r, base + C.PTS]
        add("nobles", np.where(buy, (dp - np.where(buy, pts[card], 0)) // 3, 0))
        add("no_gold_reserve", res & (before[:, 5] == 0))
        add("hoard_turns", toks(after).sum(1) >= 10)
        f = np.isnan(st[g, me, K["first_buy"]]) & buy
        st[g[f], me[f], K["first_buy"]] = rnd[f] + 1
        # turned down a move that wins on the spot (possible only for the last seat of a round)
        won = np.array([(T[x, :count[x]] == 1).any() and T[x, pick[x]] != 1 for x in g])
        add("declined_win", won)
    b = C.PL + np.arange(n) * C.PSIZE
    fin = {"points": S[:, b + C.PTS], "cards": np.stack([S[:, x + C.BON:x + C.BON + 5].sum(1) for x in b], 1),
           "colours": np.stack([np.sort(S[:, x + C.BON:x + C.BON + 5], 1)[:, ::-1][:, :2].sum(1) for x in b], 1),
           "stuck": np.stack([(S[:, x + C.RES:x + C.RES + 3] >= 0).sum(1) for x in b], 1),
           "left": np.stack([S[:, x:x + 6].sum(1) for x in b], 1),
           "win": np.array([[C.result(s, p) if s[C.OVER] else 0. for p in range(n)] for s in S]),
           "rounds": S[:, C.TURN] / n, "over": S[:, C.OVER] == 1,
           "order": (np.arange(n) - S[:, [C.START]]) % n}
    p = np.concatenate(preds)
    actual = fin["win"][p[:, 0].astype(int), p[:, 1].astype(int)]
    return st, fin, np.stack([p[:, 2], actual, p[:, 3]], 1)


def habits(st, fin):
    """Averages per player per game, plus the style of the winners."""
    t = st.reshape(-1, len(STATS))
    s = {k: float(np.nanmean(t[:, i])) for k, i in K.items()}
    buys = max(s["buy"], 1e-9)
    w = fin["win"] == 1
    ws = st[w]
    pts = fin["points"][w]
    nob, big, cards = ws[:, K["nobles"]], ws[:, K["buy3"]], fin["cards"][w]
    return {**s, "rounds": float(fin["rounds"].mean()), "unfinished": float(1 - fin["over"].mean()),
            "cards": float(fin["cards"].mean()), "stuck_reserves": float(fin["stuck"].mean()),
            "tokens_left": float(fin["left"].mean()), "reserved_share": s["buy_reserved"] / buys,
            "win_cards": float(cards.mean()), "win_points": float(pts.mean()),
            "win_noble_share": float((3 * nob).sum() / pts.sum()), "win_level3": float(big.mean()),
            "win_two_colours": float((fin["colours"][w] / np.maximum(cards, 1)).mean()),
            # three easily named ways to win
            "style_nobles": float((nob >= 2).mean()), "style_big": float(((nob == 0) & (big >= 2)).mean()),
            "style_rush": float((cards <= 12).mean()),
            "first_seat_wins": float((fin["win"] * (fin["order"] == 0)).sum() / max(fin["win"].sum(), 1))}


def elo(snaps, nets, arena, games):
    """Every pair plays; ratings fitted so that a 400-point gap means 10:1. The first snapshot is 0."""
    k = len(nets)
    W = np.full((k, k), .5)
    for i in range(k):
        for j in range(i):
            W[i, j] = arena.match(nets[i], nets[j], 2, games)
            W[j, i] = 1 - W[i, j]
    r = np.zeros(k)
    for _ in range(4000):
        e = 1 / (1 + 10 ** ((r[None] - r[:, None]) / 400))
        r += 20 * (np.clip(W, .002, .998) - e).sum(1) / k
        r -= r[0]
    return r, W


def main():
    run, games = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    set_num_threads(4)
    torch.set_num_threads(4)
    C.seed_rng(12345)
    out = os.path.join(RUNS, run)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables = C.load_tables()
    snaps = sorted(glob.glob(os.path.join(out, "snap_*.npz")))
    chosen = sorted({int(round(x)) for x in np.geomspace(1, len(snaps), 14)})
    snaps = [snaps[i - 1] for i in chosen]
    nets = [load_npz(s, dev) for s in snaps]
    played = [json.loads(str(np.load(s)["info"]))["games"] for s in snaps]
    arena = Arena(tables, dev)
    rating, W = elo(snaps, nets, arena, games)
    res = {"snaps": [os.path.basename(s) for s in snaps], "games": played, "elo": rating.tolist(), "matrix": W.tolist(),
           "vs_rules": {n: [arena.match(x, None, n, games) for x in nets] for n in (2, 3, 4)}, "habits": {}}
    for n in (2, 4):
        res["habits"][n] = []
        for i, x in enumerate(nets):
            st, fin, pred = self_play([x], n, games, tables, dev)
            res["habits"][n].append(habits(st, fin))
            if i == len(nets) - 1:
                bins = np.clip((pred[:, 0] * 10).astype(int), 0, 9)
                res[f"calibration_{n}p"] = [[float(pred[bins == b, 0].mean()), float(pred[bins == b, 1].mean()), int((bins == b).sum())]
                                            for b in range(10) if (bins == b).any()]
    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("Elo", dict(zip(played, np.round(rating).astype(int).tolist())))
    print("vs rules", {n: np.round(v, 3).tolist() for n, v in res["vs_rules"].items()})
    for n in (2, 4):
        print(f"--- {n} players, self-play, by games trained: {played}")
        for k in res["habits"][n][0]:
            print(f"{k:18}", " ".join(f"{h[k]:7.2f}" for h in res["habits"][n]))
        print("calibration (predicted, actual, count)", [(round(a, 2), round(b, 2), c) for a, b, c in res[f"calibration_{n}p"]])


if __name__ == "__main__":
    main()
