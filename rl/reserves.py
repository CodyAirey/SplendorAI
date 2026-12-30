"""
Why does the AI reserve?   python -m rl.reserves <run> [games] [snapshot numbers...]

own use   : how many reserved cards it goes on to buy
denial    : how often it reserves a card the next opponent could buy at once, against how often
            a random table card is one, and whether it still wants the card in the same position
            with that opponent's tokens taken away
blocking  : how often it removes the one table card that would let the next opponent win
"""
import json
import os
import sys

import numpy as np
import torch
from numba import njit, set_num_threads

from rl import core as C
from rl.train import ROUND_CAP, RUNS, choose, compact, load_npz, step_eval, values


@njit(cache=True)
def survey(S, cost, pts, can, wins):
    """For the next opponent: which table cards can they buy, and which would take them to 15?"""
    for b in range(len(S)):
        q = (S[b, C.ACT] + 1) % S[b, C.N]
        for i in range(15):
            c = S[b, C.TAB + i] if i < 12 else S[b, C.PL + q * C.PSIZE + C.RES + i - 12]
            can[b, i] = c >= 0 and C.shortfall(S[b], q, c, cost)[0] == 0
            wins[b, i] = can[b, i] and S[b, C.PL + q * C.PSIZE + C.PTS] + pts[c] >= 15


class Mover:
    def __init__(self, net, tables, dev, games):
        self.net, self.tables, self.dev = net, tables, dev
        self.X = np.zeros((games, C.N_ACTIONS, C.N_FEATURES), np.uint8)
        self.H, self.T = np.zeros((games, C.N_ACTIONS)), np.zeros((games, C.N_ACTIONS))
        self.acts, self.count = np.zeros((games, C.N_ACTIONS), np.int64), np.zeros(games, np.int64)
        self.flat = np.zeros((games * C.N_ACTIONS, C.N_FEATURES), np.uint8)
        self.pick, self.best, self.no = np.zeros(games, np.int64), np.zeros(games), np.zeros(games, np.bool_)

    def __call__(self, S, active):
        C.expand(S, active, *self.tables, self.X, self.H, self.T, self.acts, self.count, self.no)
        m = compact(self.X, self.count, active, self.flat)
        choose(self.count, active, values(self.net, self.flat[:m], self.dev), self.T, 0.0, self.pick, self.best)
        return self.acts[np.arange(len(S)), self.pick]


def study(net, n, games, tables, dev):
    cost, gem, pts, nreq = tables
    S, deck = np.zeros((games, C.SIZE), np.int64), np.zeros((games, 3, 40), np.int64)
    for i in range(games):
        C.deal(S[i], deck[i], n)
    active, share, zero = np.ones(games, np.bool_), np.zeros(games), np.zeros(games, np.int64)
    move, again = Mover(net, tables, dev, games), Mover(net, tables, dev, games)
    can, wins = np.zeros((games, 15), np.bool_), np.zeros((games, 15), np.bool_)
    rows = np.arange(games)
    taken, bought = {}, set()                    # (game, seat, card) -> could the opponent buy it?
    base = [0, 0]
    kept = {True: [0, 0], False: [0, 0]}         # wanted? -> [still reserved without the opponent's tokens, total]
    threat = {"seen": 0, "reserved": 0, "bought": 0, "won_first": 0}
    while active.any():
        a = move(S, active)
        survey(S, cost, pts, can, wins)
        me = S[:, C.ACT]
        res = active & (a >= C.A_RES) & (a < C.A_SKIP)
        slot = np.clip(a - C.A_RES, 0, 11)
        base[0] += can[res, :12].sum()
        base[1] += (S[res, C.TAB:C.TAB + 12] >= 0).sum()
        if res.any():
            other = S.copy()                     # same position, but the next opponent is broke
            q = C.PL + ((me + 1) % n) * C.PSIZE
            for g in range(6):
                other[rows, q + g] = 0
            same = again(other, res) == a
            for b in np.flatnonzero(res):
                w = bool(can[b, slot[b]])
                taken[(b, int(me[b]), int(S[b, C.TAB + slot[b]]))] = w
                kept[w][0] += int(same[b])
                kept[w][1] += 1
        for b in np.flatnonzero(active & (a >= C.A_BUYR) & (a < C.A_RES)):
            bought.add((b, int(me[b]), int(S[b, C.PL + me[b] * C.PSIZE + C.RES + a[b] - C.A_BUYR])))
        # one table card would give the next opponent the win, and it can be removed
        danger = active & (wins[:, :12].sum(1) == 1) & ~wins[:, 12:].any(1)
        for b in np.flatnonzero(danger):
            i = int(np.argmax(wins[b, :12]))
            options = move.acts[b, :move.count[b]]
            if not (C.A_RES + i in options or C.A_BUY + i in options):
                continue
            p = C.PL + me[b] * C.PSIZE
            card = S[b, C.TAB + a[b] - C.A_BUY] if C.A_BUY <= a[b] < C.A_BUYR else S[b, p + C.RES + a[b] - C.A_BUYR] if C.A_BUYR <= a[b] < C.A_RES else -1
            if card >= 0 and S[b, p + C.PTS] + pts[card] >= 15:
                threat["won_first"] += 1         # reaching 15 itself instead: not a failure to block
                continue
            threat["seen"] += 1
            threat["reserved"] += a[b] == C.A_RES + i
            threat["bought"] += a[b] == C.A_BUY + i
        step_eval(S, deck, active, move.acts, move.pick, tables, share, zero, ROUND_CAP)
    wanted = [k for k, w in taken.items() if w]
    rest = [k for k, w in taken.items() if not w]
    frac = lambda x, y: float(x) / y if y else float("nan")
    return {"reserves_per_player": len(taken) / games / n,
            "later_bought": frac(len(bought), len(taken)),
            "opponent_could_buy": frac(len(wanted), len(taken)), "random_card_would_be": frac(base[0], base[1]),
            "later_bought_if_denied": frac(len(bought & set(wanted)), len(wanted)),
            "later_bought_otherwise": frac(len(bought & set(rest)), len(rest)),
            "still_wants_if_denied": frac(*kept[True]), "still_wants_otherwise": frac(*kept[False]),
            "threats": threat["seen"], "blocked": frac(threat["reserved"] + threat["bought"], threat["seen"]),
            "blocked_by_reserving": frac(threat["reserved"], threat["seen"])}


def main():
    run, games = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    which = [int(x) for x in sys.argv[3:]] or [2, 4, 7, 25]
    set_num_threads(4)
    torch.set_num_threads(4)
    C.seed_rng(31)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables, out = C.load_tables(), {}
    for n in (2, 4):
        out[n] = {i: study(load_npz(os.path.join(RUNS, run, f"snap_{i:04d}.npz"), dev), n, games, tables, dev) for i in which}
        print(f"--- {n} players, snapshots {which}")
        for k in out[n][which[0]]:
            print(f"{k:24}", " ".join(f"{out[n][i][k]:8.3f}" for i in which), flush=True)
    with open(os.path.join(RUNS, run, "reserves.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
