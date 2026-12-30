"""Plays random games in the real engine and the array version side by side; they must never differ."""
import random
import sys
import time

import numpy as np

from splendor.bots import _score_move
from splendor.engine import apply_move, check_all_available_moves
from splendor.loader import load_initial_state
from rl import core as C


def main(games=300, seed=0):
    random.seed(seed)
    cost, gem, pts, nreq = C.load_tables()
    assert len(pts) == 90 and len({tuple(r) for r in nreq.tolist()}) == 10
    acts, moves, scored, nobles, ties, overs = np.zeros(C.N_ACTIONS, dtype=np.int64), 0, 0, 0, 0, 0
    t0 = time.time()
    for g in range(games):
        n = 2 + g % 3
        st, turn = load_initial_state(n), 0
        while not st.game_over and turn < 400:
            S = C.from_state(st, nreq, turn)
            k = C.legal(S, cost, acts)
            legal = check_all_available_moves(st)
            assert {C.to_move(a) for a in acts[:k]} == set(legal) and k == len(legal)
            buys = [a for a in acts[:k] if C.A_BUY <= a < C.A_RES]
            a = random.choice(buys) if buys and random.random() < .7 else random.choice(list(acts[:k]))
            me = st.active_idx
            after = S.copy()
            slot = C.apply(after, a, cost, gem, pts, nreq, True)
            back = None
            if a < C.A_BUY or C.A_RES <= a < C.A_SKIP:        # hand the engine the same discards
                raw = S.copy()
                C.apply(raw, a, cost, gem, pts, nreq, False)
                b = C.PL + me * C.PSIZE
                back = {C.GEM_NAMES[i]: int(raw[b + i] - after[b + i]) for i in range(6)}
                if not any(back.values()):
                    back = None
            if back is None and not any(m.playerVisited < 0 and all(st.players[me].bonuses[c] >= getattr(m, c) for c in C.GEM_NAMES[:5]) for m in st.nobles):
                bought = after[C.PL + me * C.PSIZE + C.PTS] - S[C.PL + me * C.PSIZE + C.PTS]
                if bought == 0:       # points and nobles are scored differently mid-move; compare the rest exactly
                    assert abs(C.heuristic(after, me, cost, gem, pts, nreq) - _score_move(st, C.to_move(a))) < 1e-6 or a >= C.A_BUY and a < C.A_RES
                    scored += 1
            apply_move(st, C.to_move(a), back)
            turn += 1
            real = C.from_state(st, nreq, turn)
            if slot >= 0:                                      # the engine has dealt; copy the row over
                r = slot // 4
                known = set(after[C.TAB + r * 4:C.TAB + r * 4 + 4]) - {-1}
                now = set(real[C.TAB + r * 4:C.TAB + r * 4 + 4]) - {-1}
                assert known <= now and len(now - known) <= 1
                after[C.TAB + r * 4:C.TAB + r * 4 + 4] = real[C.TAB + r * 4:C.TAB + r * 4 + 4]
                after[C.DECKN + r] = real[C.DECKN + r]
            assert (after == real).all(), np.flatnonzero(after != real)
            moves += 1
        if st.game_over:
            from splendor.engine import compute_winner
            win = [w[0] for w in compute_winner(st)[0]]
            S = C.from_state(st, nreq, turn)
            assert [C.result(S, p) for p in range(n)] == [1 / len(win) if p in win else 0. for p in range(n)]
            overs += 1
            ties += len(win) > 1
            nobles += sum(m.playerVisited >= 0 for m in st.nobles)
    print(f"identical over {games} games, {moves} moves ({overs} finished, {nobles} noble visits, {ties} ties, "
          f"{scored} heuristic scores matched) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
