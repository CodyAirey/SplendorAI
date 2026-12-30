# bots.py
"""
Computer opponents. Easy, medium and hard are networks trained by self-play (rl/train.py),
saved at different stages of training. They need NumPy but not PyTorch.

The hand-written rule bot at the bottom is not used in the game; it is the fixed yardstick
that training is measured against.
"""
import itertools
import os

import numpy as np

from rl import core
from splendor.paths import MODELS

from splendor.engine import GEM_ORDER, _norm, card_cost_lc, check_all_available_moves, row_to_table_and_deck

LEVELS = ("easy", "medium", "hard")


# ------------------------ Learned bots ------------------------

class LearnedBot:
    """Tries every legal move and keeps the one its network rates most likely to win."""

    tables = None

    def __init__(self, path):
        data = np.load(path)
        n = sum(k.startswith("w") for k in data.files)
        self.scale = data["scale"]
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(n)]
        if LearnedBot.tables is None:
            LearnedBot.tables = core.load_tables()

    def win_chances(self, x):
        h = x * self.scale
        for w, b in self.layers[:-1]:
            h = np.maximum(h @ w.T + b, 0)
        w, b = self.layers[-1]
        return 1 / (1 + np.exp(-(h @ w.T + b)[:, 0]))

    def choose(self, state, turn=0):
        """Returns (engine move, tokens to hand back or None)."""
        cost, gem, pts, nreq = self.tables
        S = core.from_state(state, nreq, turn)
        me = state.active_idx
        purse = core.PL + me * core.PSIZE
        acts = np.zeros(core.N_ACTIONS, dtype=np.int64)
        options = []                                            # (action, returned tokens, afterstate)
        for a in acts[:core.legal(S, cost, acts)]:
            after = S.copy()
            core.apply(after, a, cost, gem, pts, nreq, False)
            over = int(after[purse:purse + 6].sum()) - 10
            if over <= 0 or core.A_BUY <= a < core.A_RES:
                options.append((a, None, after))
                continue
            for back in set(itertools.combinations([g for g in range(5) for _ in range(after[purse + g])], over)):
                s = after.copy()
                for g in back:
                    s[purse + g] -= 1
                    s[g] += 1
                options.append((a, {core.GEM_NAMES[g]: back.count(g) for g in set(back)}, s))

        x = np.zeros((len(options), core.N_FEATURES), dtype=np.int64)
        for row, (_, _, s) in zip(x, options):
            core.encode(s, me, cost, gem, pts, nreq, row)
        value = self.win_chances(x.astype(np.float32))
        for i, (_, _, s) in enumerate(options):
            if s[core.OVER]:
                value[i] = core.result(s, me)                   # the game ends here: no need to guess
        a, back, _ = options[int(np.argmax(value))]
        return core.to_move(a), back


def make_bot(level):
    if level not in LEVELS:
        raise ValueError(f"Unknown bot: {level}")
    return LearnedBot(os.path.join(MODELS, f"{level}.npz"))


# ------------------------ Rule bot (yardstick only) ------------------------

def _shortfall(cost, tokens, bonuses):
    """Tokens still missing for a card, as (total after gold, largest single colour)."""
    gaps = [max(0, n - bonuses.get(g, 0) - tokens.get(g, 0)) for g, n in cost.items()]
    return max(0, sum(gaps) - tokens.get("gold", 0)), max(gaps, default=0)


def _card_worth(card, bonuses, nobles):
    worth = 2.0 + 3.0 * card.victoryPoints
    gem = _norm(card.gemType)
    for noble in nobles:
        if bonuses.get(gem, 0) < getattr(noble, gem):
            missing = sum(max(0, getattr(noble, g) - bonuses.get(g, 0)) for g in GEM_ORDER)
            worth += 4.0 / (1 + missing)
    return worth


def _evaluate(tokens, bonuses, points, table, reserved, nobles):
    score = 5.0 * points + 3.2 * sum(bonuses.values())
    if points >= 15:
        score += 100
    for noble in nobles:
        missing = sum(max(0, getattr(noble, g) - bonuses.get(g, 0)) for g in GEM_ORDER)
        score += 15.0 if missing == 0 else 4.0 / (1 + missing)

    prospects = []
    for card, held in [(c, False) for c in table] + [(c, True) for c in reserved]:
        total, biggest = _shortfall(card_cost_lc(card), tokens, bonuses)
        turns = max((total + 2) // 3, (biggest + 1) // 2 if total else 0)
        prospects.append(_card_worth(card, bonuses, nobles) * 0.72 ** turns * (1.05 if held else 1.0))
    prospects.sort(reverse=True)
    score += sum(w * v for w, v in zip((0.8, 0.35, 0.2), prospects))

    total_tokens = sum(tokens.values())
    score += 0.12 * min(total_tokens, 10) + 0.35 * tokens.get("gold", 0)
    score -= 0.9 * max(0, total_tokens - 10) + 0.5 * len(reserved)
    return score


def _score_move(state, move):
    kind, payload = move
    p = state.players[state.active_idx]
    tokens, bonuses, points = dict(p.tokens), dict(p.bonuses), p.points
    table = list(state.table_t1 + state.table_t2 + state.table_t3)
    reserved = list(p.reserved)
    nobles = [n for n in state.nobles if n.playerVisited == -1]

    if kind == "TAKE_3":
        for g in payload:
            tokens[_norm(g)] += 1
    elif kind == "TAKE_2":
        tokens[_norm(payload)] += 2
    elif kind in ("BUY", "RESERVE"):
        row, col = payload
        card = reserved[col] if row == "R" else row_to_table_and_deck(state, row)[0][col]
        source = reserved if row == "R" else table
        source[:] = [c for c in source if c is not card]
        if kind == "RESERVE":
            reserved.append(card)
            if state.bank.get("gold", 0) > 0:
                tokens["gold"] += 1
        else:
            for g, n in card_cost_lc(card).items():
                need = max(0, n - bonuses.get(g, 0))
                used = min(need, tokens[g])
                tokens[g] -= used
                tokens["gold"] -= need - used
            gem = _norm(card.gemType)
            bonuses[gem] = bonuses.get(gem, 0) + 1
            points += card.victoryPoints
    return _evaluate(tokens, bonuses, points, table, reserved, nobles)
