"""
Is a habit useful or just a tic?   python -m rl.ablate <snapshot.npz> [games]

One copy of the network is forbidden from doing something and plays the unrestricted original.
Losing ground means the habit was earning its keep; gaining ground means it was a bad habit.
"""
import json
import sys

import numpy as np
import torch
from numba import set_num_threads

from rl import core as C
from rl.reserves import survey
from rl.train import Arena, load_npz


def held(S):
    b = C.PL + S[:, C.ACT] * C.PSIZE
    return b, np.arange(len(S))


def tokens(S):
    b, r = held(S)
    return S[r[:, None], b[:, None] + np.arange(6)].sum(1)


def reserves(S):
    b, r = held(S)
    return (S[r[:, None], b[:, None] + C.RES + np.arange(3)] >= 0).sum(1)


def ignores_threat(S, a):
    """Moves that leave the only table card the next opponent needs to win, unless they reach 15 themselves."""
    can, wins = np.zeros((len(S), 15), bool), np.zeros((len(S), 15), bool)
    survey(S, COST, PTS, can, wins)
    danger = (wins[:, :12].sum(1) == 1) & ~wins[:, 12:].any(1)
    card = np.argmax(wins[:, :12], 1)
    b, r = held(S)
    table, mine = (a >= C.A_BUY) & (a < C.A_BUYR), (a >= C.A_BUYR) & (a < C.A_RES)
    got = np.where(table, S[r, C.TAB + np.clip(a - C.A_BUY, 0, 11)], S[r, b + C.RES + np.clip(a - C.A_BUYR, 0, 2)])
    wins_now = (table | mine) & (S[r, b + C.PTS] + PTS[got] >= 15)
    return danger & (a != C.A_RES + card) & (a != C.A_BUY + card) & ~wins_now


COST, _, PTS, _ = C.load_tables()
is_res = lambda a: (a >= C.A_RES) & (a < C.A_SKIP)
BANS = {
    "nothing (control)": lambda S, a: np.zeros(len(a), bool),
    "ever reserving": lambda S, a: is_res(a),
    "holding a 3rd reserve": lambda S, a: is_res(a) & (reserves(S) >= 2),
    "reserving with no gold left": lambda S, a: is_res(a) & (S[:, 5] == 0),
    "taking gems it must hand back": lambda S, a: ((a < 10) & (tokens(S) > 7)) | ((a >= 10) & (a < 15) & (tokens(S) > 8)),
    "taking 2 of a colour": lambda S, a: (a >= 10) & (a < 15),
    "leaving a card that lets the next player win": ignores_threat,
    "buying level 3 cards": lambda S, a: (a >= C.A_BUY) & (a < C.A_BUY + 4),
}


def main():
    path, games = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    set_num_threads(4)
    torch.set_num_threads(4)
    C.seed_rng(77)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arena, net, out = Arena(C.load_tables(), dev), load_npz(path, dev), {}
    for name, ban in BANS.items():
        out[name] = {n: float(arena.match(net, net, n, games, ban)) for n in (2, 4)}
        print(f"forbid {name:45} 2p {out[name][2]:.3f} (even .500)   4p {out[name][4]:.3f} (even .250)", flush=True)
    with open(path.replace(".npz", "_ablation.json"), "w") as f:
        json.dump({"games": games, "results": out}, f, indent=1)


if __name__ == "__main__":
    main()
