"""
Splendor on flat integer arrays, for training and for the learned bots.

Compiled with numba when it is installed (training needs that for speed); without it the
same code runs as plain Python, which is fast enough to choose one move at a time.
The rules mirror splendor/engine.py; rl/check.py proves the two agree.

A move is judged by its *afterstate*: the position right after the move, before a new card
is dealt. The network estimates the mover's chance of winning from there.
"""
import numpy as np

try:
    from numba import njit, prange
    COMPILED = True
except ImportError:
    COMPILED = False
    prange = range

    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)

# ---- layout of one game (row 0 of the table is level 3, as in engine.py) ----
BANK, TAB, DECKN, NOB, NOWN, PL = 0, 6, 18, 21, 26, 31
PSIZE, TOK, BON, PTS, RES = 15, 0, 6, 11, 12
N, START, ACT, ENDG, TURN, OVER = 91, 92, 93, 94, 95, 96
SIZE = 97

# ---- actions ----
TAKE3 = np.array([(a, b, c) for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)], dtype=np.int64)
A_TAKE2, A_BUY, A_BUYR, A_RES, A_SKIP, N_ACTIONS = 10, 15, 27, 30, 42, 43

# ---- features ----
F_TABLE, F_RES, F_PLAYER, F_NOBLE = 16, 15, 16, 10
N_FEATURES = 12 * F_TABLE + 12 * F_RES + 4 * F_PLAYER + 5 * F_NOBLE + 18


def feature_scale():
    card = [1] * 6 + [1 / 5] + [1 / 7] * 5
    table = card + [1 / 10, 1, 1 / 10, 1]
    res = card + [1 / 10, 1, 1 / 10]
    player = [1 / 7] * 5 + [1 / 5] + [1 / 7] * 5 + [1 / 15, 1 / 3, 1 / 15, 1 / 10, 1]
    noble = [1] + [1 / 4] * 5 + [1 / 9] * 4
    misc = [1 / 7] * 5 + [1 / 5] + [1] * 8 + [1 / 30] + [1 / 40] * 3
    s = table * 12 + res * 12 + player * 4 + noble * 5 + misc
    assert len(s) == N_FEATURES
    return np.array(s, dtype=np.float32)


@njit(cache=True)
def shortfall(S, p, c, cost):
    """(tokens still missing after gold, tokens to pay after discounts)."""
    base = PL + p * PSIZE
    gap = need = 0
    for g in range(5):
        d = cost[c, g] - S[base + BON + g]
        if d > 0:
            need += d
            d -= S[base + TOK + g]
            if d > 0:
                gap += d
    gap -= S[base + TOK + 5]
    return (gap if gap > 0 else 0), need


@njit(cache=True)
def legal(S, cost, out):
    """Fill out with legal action codes; returns how many."""
    p = S[ACT]
    base, k = PL + p * PSIZE, 0
    for i in range(10):
        if S[TAKE3[i, 0]] > 0 and S[TAKE3[i, 1]] > 0 and S[TAKE3[i, 2]] > 0:
            out[k] = i
            k += 1
    for g in range(5):
        if S[g] >= 4:
            out[k] = A_TAKE2 + g
            k += 1
    room = S[base + RES + 2] < 0
    for i in range(12):
        c = S[TAB + i]
        if c >= 0:
            if shortfall(S, p, c, cost)[0] == 0:
                out[k] = A_BUY + i
                k += 1
            if room:
                out[k] = A_RES + i
                k += 1
    for i in range(3):
        c = S[base + RES + i]
        if c >= 0 and shortfall(S, p, c, cost)[0] == 0:
            out[k] = A_BUYR + i
            k += 1
    if k == 0:
        out[0] = A_SKIP
        k = 1
    return k


@njit(cache=True)
def apply(S, a, cost, gem, pts, nreq, auto_discard):
    """
    Play action a in place, without dealing a replacement card.
    Returns the emptied table slot, or -1. With auto_discard, tokens over ten go back
    from the largest colour pile, avoiding colours just taken when possible.
    """
    p = S[ACT]
    base, slot = PL + p * PSIZE, -1
    t0 = t1 = t2 = -1
    if a < A_TAKE2:
        t0, t1, t2 = TAKE3[a, 0], TAKE3[a, 1], TAKE3[a, 2]
        for i in range(3):
            g = TAKE3[a, i]
            S[g] -= 1
            S[base + g] += 1
    elif a < A_BUY:
        t0 = a - A_TAKE2
        S[t0] -= 2
        S[base + t0] += 2
    elif a < A_RES:
        if a < A_BUYR:
            slot = a - A_BUY
            c = S[TAB + slot]
            S[TAB + slot] = -1
        else:
            i = a - A_BUYR
            c = S[base + RES + i]
            for j in range(i, 2):
                S[base + RES + j] = S[base + RES + j + 1]
            S[base + RES + 2] = -1
        for g in range(5):
            need = cost[c, g] - S[base + BON + g]
            if need > 0:
                use = min(need, S[base + g])
                S[base + g] -= use
                S[g] += use
                S[base + 5] -= need - use
                S[5] += need - use
        S[base + BON + gem[c]] += 1
        S[base + PTS] += pts[c]
        for i in range(5):
            nb = S[NOB + i]
            if nb >= 0 and S[NOWN + i] < 0:
                ok = True
                for g in range(5):
                    if S[base + BON + g] < nreq[nb, g]:
                        ok = False
                        break
                if ok:
                    S[NOWN + i] = p
                    S[base + PTS] += 3
                    break
        if S[base + PTS] >= 15:
            S[ENDG] = 1
    elif a < A_SKIP:
        slot = a - A_RES
        for j in range(3):
            if S[base + RES + j] < 0:
                S[base + RES + j] = S[TAB + slot]
                break
        S[TAB + slot] = -1
        if S[5] > 0:
            S[5] -= 1
            S[base + 5] += 1

    if auto_discard and (a < A_BUY or a >= A_RES):
        total = 0
        for g in range(6):
            total += S[base + g]
        while total > 10:
            best, bg = -99, 0
            for g in range(5):
                if S[base + g] > 0:
                    v = S[base + g] - (20 if g == t0 or g == t1 or g == t2 else 0)
                    if v > best:
                        best, bg = v, g
            S[base + bg] -= 1
            S[bg] += 1
            total -= 1

    S[TURN] += 1
    if S[ENDG] and p == (S[START] + S[N] - 1) % S[N]:
        S[OVER] = 1
    else:
        S[ACT] = (p + 1) % S[N]
    return slot


@njit(cache=True)
def result(S, p):
    """1 for a win, a share of 1 for a tie, 0 for a loss."""
    best_p, best_c, share, mine = -1, 99, 0, False
    for q in range(S[N]):
        base = PL + q * PSIZE
        c = 0
        for g in range(5):
            c += S[base + BON + g]
        s = S[base + PTS]
        if s > best_p or (s == best_p and c < best_c):
            best_p, best_c, share, mine = s, c, 1, q == p
        elif s == best_p and c == best_c:
            share += 1
            mine = mine or q == p
    return 1.0 / share if mine else 0.0


@njit(cache=True)
def encode(S, me, cost, gem, pts, nreq, x):
    """Write the position as player `me` sees it into x (small non-negative integers)."""
    x[:] = 0
    n, k = S[N], 0
    for i in range(12):
        c = S[TAB + i]
        if c >= 0:
            x[k] = 1
            x[k + 1 + gem[c]] = 1
            x[k + 6] = pts[c]
            for g in range(5):
                x[k + 7 + g] = cost[c, g]
            gap, need = shortfall(S, me, c, cost)
            x[k + 12] = gap
            x[k + 13] = gap == 0
            x[k + 14] = need
            for j in range(1, n):
                if shortfall(S, (me + j) % n, c, cost)[0] == 0:
                    x[k + 15] = 1
                    break
        k += F_TABLE
    for j in range(4):
        if j < n:
            q = (me + j) % n
            for i in range(3):
                c = S[PL + q * PSIZE + RES + i]
                if c >= 0:
                    kk = k + i * F_RES
                    x[kk] = 1
                    x[kk + 1 + gem[c]] = 1
                    x[kk + 6] = pts[c]
                    for g in range(5):
                        x[kk + 7 + g] = cost[c, g]
                    gap, need = shortfall(S, q, c, cost)
                    x[kk + 12] = gap
                    x[kk + 13] = gap == 0
                    x[kk + 14] = need
        k += 3 * F_RES
    for j in range(4):
        if j < n:
            base = PL + ((me + j) % n) * PSIZE
            cards = toks = held = 0
            for g in range(6):
                x[k + g] = S[base + g]
                toks += S[base + g]
            for g in range(5):
                x[k + 6 + g] = S[base + BON + g]
                cards += S[base + BON + g]
            for i in range(3):
                held += S[base + RES + i] >= 0
            x[k + 11] = S[base + PTS]
            x[k + 12] = held
            x[k + 13] = cards
            x[k + 14] = toks
            x[k + 15] = 1
        k += F_PLAYER
    for i in range(5):
        nb = S[NOB + i]
        if nb >= 0 and S[NOWN + i] < 0:
            x[k] = 1
            for g in range(5):
                x[k + 1 + g] = nreq[nb, g]
            for j in range(n):
                base, miss = PL + ((me + j) % n) * PSIZE, 0
                for g in range(5):
                    d = nreq[nb, g] - S[base + BON + g]
                    if d > 0:
                        miss += d
                x[k + 6 + j] = miss
        k += F_NOBLE
    for g in range(6):
        x[k + g] = S[g]
    x[k + 6] = S[ENDG]
    x[k + 7 + (S[START] + n - 1 - me) % n] = 1      # how many players move after me this round
    x[k + 11 + n - 2] = 1
    x[k + 14] = min(S[TURN] // n, 60)
    for r in range(3):
        x[k + 15 + r] = S[DECKN + r]


# ---- the old hand-written bot, kept as a fixed yardstick (same formula as bots.py) ----

@njit(cache=True)
def heuristic(S, p, cost, gem, pts, nreq):
    base = PL + p * PSIZE
    cards = toks = held = 0
    for g in range(5):
        cards += S[base + BON + g]
    for g in range(6):
        toks += S[base + g]
    score = 5.0 * S[base + PTS] + 3.2 * cards + (100.0 if S[base + PTS] >= 15 else 0.0)
    boost = np.zeros(5)
    for i in range(5):
        nb = S[NOB + i]
        if nb >= 0 and S[NOWN + i] < 0:
            miss = 0
            for g in range(5):
                miss += max(0, nreq[nb, g] - S[base + BON + g])
            score += 4.0 / (1 + miss)
            for g in range(5):
                if S[base + BON + g] < nreq[nb, g]:
                    boost[g] += 4.0 / (1 + miss)
    b0 = b1 = b2 = 0.0
    for i in range(15):
        c = S[TAB + i] if i < 12 else S[base + RES + i - 12]
        if c < 0:
            continue
        held += i >= 12
        big = 0
        for g in range(5):
            big = max(big, cost[c, g] - S[base + BON + g] - S[base + g])
        gap = shortfall(S, p, c, cost)[0]
        turns = max((gap + 2) // 3, (big + 1) // 2 if gap else 0)
        v = (2.0 + 3.0 * pts[c] + boost[gem[c]]) * 0.72 ** turns * (1.05 if i >= 12 else 1.0)
        if v > b0:
            b0, b1, b2 = v, b0, b1
        elif v > b1:
            b1, b2 = v, b1
        elif v > b2:
            b2 = v
    return score + 0.8 * b0 + 0.35 * b1 + 0.2 * b2 + 0.12 * min(toks, 10) + 0.35 * S[base + 5] - 0.5 * held


# ---- batches of games ----

@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def deal(S, deck, n):
    """Start a fresh n-player game. deck[row] holds the undealt card indices."""
    S[:] = 0
    for g in range(5):
        S[g] = 7 if n == 4 else n + 2
    S[5] = 5
    first = np.array([70, 40, 0])       # card index ranges for levels 3, 2, 1
    size = np.array([20, 30, 40])
    for r in range(3):
        m = size[r]
        for i in range(m):
            deck[r, i] = first[r] + i
        for i in range(m - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            deck[r, i], deck[r, j] = deck[r, j], deck[r, i]
        for i in range(4):
            S[TAB + r * 4 + i] = deck[r, m - 1 - i]
        S[DECKN + r] = m - 4
    order = np.random.permutation(10)
    for i in range(5):
        S[NOB + i] = order[i] if i <= n else -1
        S[NOWN + i] = -1
    for p in range(4):
        for i in range(3):
            S[PL + p * PSIZE + RES + i] = -1
    S[N] = n
    S[START] = S[ACT] = np.random.randint(0, n)


@njit(cache=True)
def refill(S, deck, slot):
    if slot >= 0:
        r = slot // 4
        if S[DECKN + r] > 0:
            S[DECKN + r] -= 1
            S[TAB + slot] = deck[r, S[DECKN + r]]


@njit(cache=True, parallel=True)
def expand(SS, active, cost, gem, pts, nreq, X, H, T, acts, count, want_h):
    """All afterstates of each active game: features X, heuristic score H, exact value T if the game ends (else -1)."""
    for b in prange(SS.shape[0]):
        count[b] = 0
        if not active[b]:
            continue
        k = legal(SS[b], cost, acts[b])
        me = SS[b, ACT]
        for i in range(k):
            s = SS[b].copy()
            apply(s, acts[b, i], cost, gem, pts, nreq, True)
            T[b, i] = result(s, me) if s[OVER] else -1.0
            if want_h[b]:
                H[b, i] = heuristic(s, me, cost, gem, pts, nreq)
            else:
                encode(s, me, cost, gem, pts, nreq, X[b, i])
        count[b] = k


@njit(cache=True)
def advance(S, deck, a, cost, gem, pts, nreq):
    refill(S, deck, apply(S, a, cost, gem, pts, nreq, True))


def load_tables():
    """Card and noble data as arrays, in the order the CSV files list them (level 1, 2, 3)."""
    import os
    from splendor.loader import load_cards, load_nobles
    from splendor.paths import DATA
    gems = ["Diamond", "Sapphire", "Emerald", "Ruby", "Onyx"]
    cards = [c for r in (1, 2, 3) for c in load_cards(os.path.join(DATA, f"rank{r}_cards.csv"), r)]
    nobles = load_nobles(os.path.join(DATA, "nobles.csv"))
    cost = np.array([[c.cost[g] for g in gems] for c in cards], dtype=np.int64)
    gem = np.array([gems.index(c.gemType) for c in cards], dtype=np.int64)
    pts = np.array([c.victoryPoints for c in cards], dtype=np.int64)
    nreq = np.array([[getattr(x, g.lower()) for g in gems] for x in nobles], dtype=np.int64)
    return cost, gem, pts, nreq


# ---- bridge to the real game ----

GEM_NAMES = ["diamond", "sapphire", "emerald", "ruby", "onyx", "gold"]


def card_index(card):
    level, i = card.id[1:].split("-")
    return {1: 0, 2: 40, 3: 70}[int(level)] + int(i) - 1


def from_state(state, nreq, turn=0):
    """engine GameState -> flat array."""
    S = np.zeros(SIZE, dtype=np.int64)
    S[TAB:TAB + 12] = -1
    S[NOB:NOB + 10] = -1
    S[:6] = [state.bank[g] for g in GEM_NAMES]
    for r, (table, deck) in enumerate(((state.table_t3, state.deck_t3), (state.table_t2, state.deck_t2), (state.table_t1, state.deck_t1))):
        for i, c in enumerate(table[:4]):
            S[TAB + r * 4 + i] = card_index(c)
        S[DECKN + r] = len(deck)
    rows = [tuple(r) for r in nreq.tolist()]
    for i, nb in enumerate(state.nobles[:5]):
        S[NOB + i] = rows.index(tuple(getattr(nb, g) for g in GEM_NAMES[:5]))
        S[NOWN + i] = nb.playerVisited
    for p in range(4):
        base = PL + p * PSIZE
        S[base + RES:base + RES + 3] = -1
        if p < len(state.players):
            pl = state.players[p]
            S[base:base + 6] = [pl.tokens[g] for g in GEM_NAMES]
            S[base + BON:base + BON + 5] = [pl.bonuses[g] for g in GEM_NAMES[:5]]
            S[base + PTS] = pl.points
            for i, c in enumerate(pl.reserved):
                S[base + RES + i] = card_index(c)
    S[N], S[START], S[ACT] = len(state.players), state.start_idx, state.active_idx
    S[ENDG], S[TURN], S[OVER] = state.endgame, turn, state.game_over
    return S


def to_move(a):
    """Action code -> engine move."""
    letters = "DSERO"
    a = int(a)
    if a < A_TAKE2:
        return "TAKE_3", tuple(letters[g] for g in TAKE3[a])
    if a < A_BUY:
        return "TAKE_2", letters[a - A_TAKE2]
    if a < A_BUYR:
        return "BUY", divmod(a - A_BUY, 4)
    if a < A_RES:
        return "BUY", ("R", a - A_BUYR)
    if a < A_SKIP:
        return "RESERVE", divmod(a - A_RES, 4)
    return "SKIP", None
