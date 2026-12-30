# ui_components.py
"""
Layout and drawing. Everything is positioned on a 1600x900 logical canvas; View maps
that to the real window, so the game can be resized without going blurry.
Draw functions register clickable areas on the View as they go.
"""
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import pygame

from splendor import assets as A
from splendor.assets import BRASS, INK, IVORY
from splendor.engine import GEM_ORDER, GEM_ORDER_WITH_GOLD, card_cost_lc, player_can_afford, _norm

LW, LH = 1600, 900
MUTED = (164, 186, 174)
GOOD = (142, 220, 160)
BAD = (255, 158, 140)
PANEL = (7, 24, 21, 205)
PANEL_EDGE = (62, 104, 90, 255)

CARD_W, CARD_H, GAP = 140, 196, 14
LEFT, NOBLE_Y, CARDS_Y = 24, 20, 158
NOBLE_W, NOBLE_H = 138, 120
BANK_X, BANK_D = 806, 84
TRAY = pygame.Rect(24, 788, 900, 96)
SIDE_X, SIDE_W = 948, 628
PLAYER_H, PLAYER_GAP = 207, 12
MINI_W, MINI_H = 88, 123


class View:
    def __init__(self):
        self.S, self.ox, self.oy = 1.0, 0, 0
        self.mouse = (-1, -1)
        self.hits: List[Tuple[pygame.Rect, str, object]] = []
        self.screen = None

    def attach(self, screen):
        w, h = screen.get_size()
        scale = max(0.3, min(w / LW, h / LH))
        if scale != self.S or self.screen is None:
            A.clear_cache()
        self.screen, self.S = screen, scale
        self.ox, self.oy = int((w - LW * scale) / 2), int((h - LH * scale) / 2)

    # --- coordinates ---
    def px(self, n):
        return max(1, int(round(n * self.S)))

    def at(self, x, y):
        return self.ox + x * self.S, self.oy + y * self.S

    def rect(self, r):
        return pygame.Rect(*self.at(r[0], r[1]), self.px(r[2]), self.px(r[3]))

    def set_mouse(self, pos):
        self.mouse = ((pos[0] - self.ox) / self.S, (pos[1] - self.oy) / self.S)

    def over(self, r):
        return pygame.Rect(r).collidepoint(self.mouse)

    # --- hits ---
    def hit(self, r, kind, payload=None):
        self.hits.append((pygame.Rect(r), kind, payload))

    def pick(self):
        for r, kind, payload in reversed(self.hits):
            if r.collidepoint(self.mouse):
                return kind, payload
        return None, None

    # --- drawing ---
    def blit(self, img, x, y):
        self.screen.blit(img, self.at(x, y))

    def blit_c(self, img, cx, cy):
        self.screen.blit(img, img.get_rect(center=self.at(cx, cy)))

    def box(self, r, fill=PANEL, edge=PANEL_EDGE, radius=12, bw=1.5):
        self.blit(A.rounded(self.px(r[2]), self.px(r[3]), self.px(radius), fill, edge, max(1, bw * self.S) if edge else 0), r[0], r[1])

    def text(self, s, x, y, size=17, colour=IVORY, align="left", kind="body", bold=False, max_w=None):
        """Draw a line of text, vertically centred on y. Returns its logical width."""
        f = A.font(kind, size * self.S, bold)
        if max_w:
            while size > 11 and f.size(s)[0] > max_w * self.S:
                size -= 1
                f = A.font(kind, size * self.S, bold)
        img = f.render(s, True, colour)
        r = img.get_rect()
        setattr(r, {"left": "midleft", "center": "center", "right": "midright"}[align], self.at(x, y))
        self.screen.blit(img, r)
        return r.w / self.S

    def dim(self, alpha=170):
        s = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        s.fill((4, 14, 12, alpha))
        self.screen.blit(s, (0, 0))

    def button(self, r, label, kind, payload=None, enabled=True, primary=False, key="", size=18):
        hot = enabled and self.over(r)
        if not enabled:
            fill, edge, ink = (30, 48, 43, 255), (52, 74, 67, 255), (112, 134, 125)
        elif primary:
            fill, edge, ink = ((236, 200, 122, 255) if hot else (*BRASS, 255)), (255, 232, 170, 255), INK
        else:
            fill, edge, ink = ((58, 104, 89, 255) if hot else (36, 72, 61, 255)), (104, 150, 132, 255), IVORY
        self.box(r, fill, edge, 9)
        cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
        if key:
            self.text(label, cx, cy - 7, size, ink, "center", bold=primary, max_w=r[2] - 12)
            self.text(key, cx, cy + 14, 12, ink, "center")
        else:
            self.text(label, cx, cy, size, ink, "center", bold=primary, max_w=r[2] - 12)
        if enabled:
            self.hit(r, kind, payload)


@dataclass
class Scene:
    """Everything the board needs to know beyond the game state itself."""
    names: List[str]
    last: Dict[int, str] = field(default_factory=dict)      # latest action per player
    log: List[Tuple[int, str]] = field(default_factory=list)
    interactive: bool = False                               # a human may act now
    selected: Optional[Tuple] = None                        # (row, col) or ("R", idx)
    picks: List[str] = field(default_factory=list)          # gems being taken
    hidden: Set[Tuple] = field(default_factory=set)         # slots waiting for a dealt card
    show_value: bool = False


# ------------------------ Geometry ------------------------

def slot_rect(row, col):
    """Row 0 is level 3, as in the engine. Column -1 is the deck."""
    return pygame.Rect(LEFT + (col + 1) * (CARD_W + GAP), CARDS_Y + row * (CARD_H + GAP), CARD_W, CARD_H)


def bank_centre(gem):
    return BANK_X + BANK_D / 2, CARDS_Y + 46 + GEM_ORDER_WITH_GOLD.index(gem) * 104.5


def player_rect(i):
    return pygame.Rect(SIDE_X, 20 + i * (PLAYER_H + PLAYER_GAP), SIDE_W, PLAYER_H)


def reserve_rect(player, i):
    r = player_rect(player)
    return pygame.Rect(r.right - 14 - (3 - i) * MINI_W - (2 - i) * 8, r.y + 70, MINI_W, MINI_H)


def wallet_centre(player, gem):
    r = player_rect(player)
    return r.x + 42 + GEM_ORDER_WITH_GOLD.index(gem) * 51, r.y + 148


def noble_rects(n):
    x0 = LEFT + CARD_W + GAP
    x0 += (5 - n) * (NOBLE_W + GAP) / 2
    return [pygame.Rect(x0 + i * (NOBLE_W + GAP), NOBLE_Y, NOBLE_W, NOBLE_H) for i in range(n)]


# ------------------------ Pieces ------------------------

def noble_reqs(noble):
    return tuple((g, getattr(noble, g)) for g in GEM_ORDER if getattr(noble, g) > 0)


def card_image(v, card, w=CARD_W, h=CARD_H):
    seed = zlib.crc32(str(card.id).encode())
    return A.card_face(v.px(w), v.px(h), card.rank, _norm(card.gemType), card.victoryPoints,
                       tuple(card_cost_lc(card).items()), seed)


def draw_card(v, card, r, glow=None, lift=False, value=False):
    y = r.y - (5 if lift else 0)
    k = r.w / CARD_W
    pad = 13 * k
    if glow:
        v.blit(A.glow(v.px(r.w), v.px(r.h), v.px(pad), v.px(12 * k), glow), r.x - pad, y - pad)
    else:
        v.blit(A.shadow(v.px(r.w), v.px(r.h), v.px(pad), v.px(12 * k)), r.x - pad, y - pad + 4)
    v.blit(card_image(v, card, r.w, r.h), r.x, y)
    if value and card.victoryPoints:
        tag = (r.right - 62 * k, y + 46 * k, 56 * k, 20 * k)
        v.box(tag, (14, 13, 18, 190), None, 6)
        v.text(f"{card.getCostPerPoint():.2f}/pt", tag[0] + tag[2] / 2, tag[1] + tag[3] / 2, 12 * k, IVORY, "center")


def draw_token(v, gem, cx, cy, d, count=None, dim=False):
    img = A.token(gem, v.px(d), count is None)
    if dim:
        img = img.copy()
        img.set_alpha(70)
    v.blit_c(img, cx, cy)
    if count is not None:
        ink = INK if gem in ("diamond", "gold") else IVORY
        v.text(str(count), cx, cy - 1, d * .5, MUTED if dim else ink, "center", bold=True)


def draw_nobles(v, state, scene):
    shown = state.nobles[:len(state.players) + 1]
    for noble, r in zip(shown, noble_rects(len(shown))):
        v.blit(A.shadow(v.px(r.w), v.px(r.h), v.px(13), v.px(12)), r.x - 13, r.y - 9)
        reqs = noble_reqs(noble)
        img = A.noble_face(v.px(r.w), v.px(r.h), noble.victoryPoints, reqs, zlib.crc32(f"{reqs}188".encode()))
        owner = noble.playerVisited
        if owner != -1:
            img = img.copy()
            img.set_alpha(120)
        v.blit(img, r.x, r.y)
        if owner != -1:
            v.box((r.x + 6, r.centery - 14, r.w - 12, 28), (*BRASS, 245), None, 7)
            v.text(scene.names[owner], r.centerx, r.centery, 15, INK, "center", bold=True, max_w=r.w - 20)
        elif scene.interactive and v.over(r):
            bonuses = state.players[state.active_idx].bonuses
            missing = [f"{n - bonuses.get(g, 0)} {g}" for g, n in reqs if n > bonuses.get(g, 0)]
            draw_tip(v, r.centerx, r.bottom + 20, "You still need cards: " + ", ".join(missing) if missing else "Ready to visit you")


def draw_tip(v, cx, cy, s):
    w = A.font("body", 15 * v.S).size(s)[0] / v.S + 24
    cx = max(w / 2 + 8, min(LW - w / 2 - 8, cx))
    v.tips = getattr(v, "tips", [])
    v.tips.append((cx, cy, w, s))


def draw_market(v, state, scene):
    me = state.players[state.active_idx]
    rows = [(state.table_t3, state.deck_t3, 3), (state.table_t2, state.deck_t2, 2), (state.table_t1, state.deck_t1, 1)]
    for row, (table, deck, tier) in enumerate(rows):
        d = slot_rect(row, -1)
        if deck:
            for off in (6, 3):
                v.box((d.x + off, d.y + off, d.w, d.h), (222, 212, 188, 255), (90, 80, 66, 255), 10, 1)
            v.blit(A.card_back(v.px(d.w), v.px(d.h), tier), d.x, d.y)
            v.text(str(len(deck)), d.centerx, d.centery - 6, 34, IVORY, "center", "display", True)
            v.text("left", d.centerx, d.centery + 19, 13, IVORY, "center")
        else:
            v.box(d, (0, 0, 0, 50), PANEL_EDGE, 10)
        for col in range(4):
            r = slot_rect(row, col)
            if col >= len(table):
                v.box(r, (0, 0, 0, 40), PANEL_EDGE, 10)
                continue
            if (row, col) in scene.hidden:
                continue
            card = table[col]
            chosen = scene.selected == (row, col)
            glow = (255, 250, 230) if chosen else BRASS if scene.interactive and player_can_afford(me, card) else None
            draw_card(v, card, r, glow, scene.interactive and (chosen or v.over(r)), scene.show_value)
            if scene.interactive:
                v.hit(r, "card", (row, col))


def draw_bank(v, state, scene):
    for gem in GEM_ORDER_WITH_GOLD:
        cx, cy = bank_centre(gem)
        n = state.bank.get(gem, 0) - scene.picks.count(gem)
        r = pygame.Rect(cx - BANK_D / 2, cy - BANK_D / 2, BANK_D + 36, BANK_D)
        hot = scene.interactive and n > 0 and v.over(r)
        for i in range(min(3, n) - 1, 0, -1):
            draw_token(v, gem, cx + 2 * i, cy + 4 * i, BANK_D)
        draw_token(v, gem, cx, cy - (4 if hot else 0), BANK_D, dim=n <= 0)
        v.text(str(n), cx + BANK_D / 2 + 22, cy, 28, IVORY if n else MUTED, "center", "display", True)
        if scene.interactive:
            v.hit(r, "bank", gem)
            if hot and gem != "gold":
                draw_tip(v, cx, cy - 58, gem.capitalize())
            elif gem == "gold" and v.over(r):
                draw_tip(v, cx, cy - 58, "Gold is a wildcard. Reserve a card to get one.")


def draw_player(v, state, scene, i):
    p, r = state.players[i], player_rect(i)
    active = i == state.active_idx and not state.game_over
    if active:
        v.blit(A.glow(v.px(r.w), v.px(r.h), v.px(10), v.px(14), BRASS), r.x - 10, r.y - 10)
    v.box(r, (14, 44, 38, 255) if active else PANEL, (*BRASS, 255) if active else PANEL_EDGE, 14, 2 if active else 1.5)

    w = v.text(scene.names[i], r.x + 18, r.y + 24, 21, IVORY, bold=True, max_w=190)
    if i == state.start_idx:
        v.text("starts", r.x + 28 + w, r.y + 26, 13, MUTED)
    v.text(scene.last.get(i, ""), r.x + 18, r.y + 50, 14, MUTED, max_w=460)
    v.text(str(p.points), r.right - 76, r.y + 32, 40, BRASS, "right", "display", True)
    v.text("/ 15 pts", r.right - 68, r.y + 38, 15, MUTED)

    for gem in GEM_ORDER_WITH_GOLD:
        cx, cy = wallet_centre(i, gem)
        if gem != "gold":
            n = p.bonuses.get(gem, 0)
            dark, body, _ = A.GEM_TONES[gem]
            fill = (*(A.mix(dark, body, .7) if n else (22, 46, 41)), 255)
            v.box((cx - 21, cy - 66, 42, 40), fill, (*IVORY, 255) if n else PANEL_EDGE, 7)
            ink = (INK if gem == "diamond" else IVORY) if n else (92, 118, 108)
            v.text(str(n), cx + 9, cy - 46, 20, ink, "center", bold=True)
            img = A.gem(gem, v.px(17))
            v.blit_c(img, cx - 9, cy - 46)
        n = p.tokens.get(gem, 0)
        draw_token(v, gem, cx, cy, 42, n, dim=not n)
    total, bought = sum(p.tokens.values()), sum(p.bonuses.values())
    v.text(f"{total} / 10 tokens", r.x + 18, r.bottom - 19, 14, BAD if total >= 10 else MUTED)
    v.text(f"{bought} card{'' if bought == 1 else 's'} bought", r.x + 306, r.bottom - 19, 14, MUTED, "right")

    for j in range(3):
        rr = reserve_rect(i, j)
        if j >= len(p.reserved) or ("R", i, j) in scene.hidden:
            v.box(rr, (0, 0, 0, 40), (44, 78, 68, 255), 7)
            if j >= len(p.reserved):
                v.text("reserve", rr.centerx, rr.centery, 12, (92, 118, 108), "center")
            continue
        card = p.reserved[j]
        mine = scene.interactive and active
        chosen = mine and scene.selected == ("R", j)
        glow = (255, 250, 230) if chosen else BRASS if mine and player_can_afford(p, card) else None
        draw_card(v, card, rr, glow, mine and (chosen or v.over(rr)))
        if mine:
            v.hit(rr, "card", ("R", j))
        if v.over(rr):
            v.preview = (card, rr)


def draw_log(v, state, scene):
    top = player_rect(len(state.players)).y
    if len(state.players) >= 4:
        return
    r = pygame.Rect(SIDE_X, top, SIDE_W, 884 - top)
    v.box(r)
    v.text("Game log", r.x + 18, r.y + 24, 17, IVORY, bold=True)
    y = r.y + 54
    for who, line in scene.log[::-1][:(r.h - 60) // 25]:
        v.text(f"{scene.names[who]}: {line}", r.x + 18, y, 15, IVORY if y < r.y + 60 else MUTED, max_w=r.w - 36)
        y += 25


def draw_board(v, state, scene):
    """Table, bank and players. Call draw_overlays() after the tray and any moving pieces."""
    v.hits.clear()
    v.tips, v.preview = [], None
    v.screen.blit(A.felt(*v.screen.get_size()), (0, 0))
    v.text("Splendor", LEFT + CARD_W / 2, 50, 33, BRASS, "center", "display", True, max_w=CARD_W)
    draw_nobles(v, state, scene)
    draw_market(v, state, scene)
    draw_bank(v, state, scene)
    for i in range(len(state.players)):
        draw_player(v, state, scene, i)
    draw_log(v, state, scene)


def draw_overlays(v):
    if v.preview:
        card, r = v.preview
        big = pygame.Rect(r.x - CARD_W - 22, max(10, min(LH - CARD_H - 10, r.centery - CARD_H / 2)), CARD_W, CARD_H)
        draw_card(v, card, big, value=True)
    for cx, cy, w, s in v.tips:
        v.box((cx - w / 2, cy - 15, w, 30), (10, 18, 17, 240), (*BRASS, 255), 7, 1)
        v.text(s, cx, cy, 15, IVORY, "center")
