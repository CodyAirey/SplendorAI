# assets.py
"""
Procedural artwork: gems, tokens, card scenes, noble portraits and the table.
Everything is drawn in code at the exact pixel size asked for, so it stays sharp
at any window size and there are no image files or licences to ship.
"""
import math
import random
from functools import lru_cache

import pygame

GEMS = ["diamond", "sapphire", "emerald", "ruby", "onyx"]
TOKENS = GEMS + ["gold"]

# (shadow, body, highlight)
GEM_TONES = {
    "diamond":  ((128, 146, 170), (206, 220, 234), (255, 255, 255)),
    "sapphire": ((16, 38, 116), (42, 92, 200), (150, 194, 255)),
    "emerald":  ((6, 74, 48), (24, 142, 88), (146, 234, 178)),
    "ruby":     ((104, 10, 28), (200, 34, 52), (255, 158, 150)),
    "onyx":     ((14, 13, 18), (54, 51, 62), (160, 154, 174)),
    "gold":     ((138, 88, 16), (222, 168, 48), (255, 232, 150)),
}

INK = (28, 24, 22)
IVORY = (245, 238, 220)
BRASS = (214, 174, 92)
FELT_LIGHT, FELT_DARK = (30, 84, 66), (10, 36, 31)

SS = 3  # supersampling factor for shapes


def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a[:3], b[:3]))


def _canvas(w, h, tint=(0, 0, 0)):
    """Transparent supersampled canvas; the tint keeps downscaled edges from going dark."""
    s = pygame.Surface((int(w * SS), int(h * SS)), pygame.SRCALPHA)
    s.fill((*tint[:3], 0))
    return s


def _down(s, w, h):
    return pygame.transform.smoothscale(s, (int(w), int(h)))


def clear_cache():
    for f in (gem, token, card_face, card_back, noble_face, rounded, shadow, glow, felt):
        f.cache_clear()


# ------------------------ Basic shapes ------------------------

@lru_cache(maxsize=512)
def rounded(w, h, radius, fill, border=None, bw=0):
    """Anti-aliased rounded rectangle. Colours may carry alpha."""
    s = _canvas(w, h, (border or fill))
    r = s.get_rect()
    if border and bw:
        pygame.draw.rect(s, border, r, border_radius=int(radius * SS))
        inner = r.inflate(-2 * bw * SS, -2 * bw * SS)
        pygame.draw.rect(s, fill, inner, border_radius=max(0, int((radius - bw) * SS)))
    else:
        pygame.draw.rect(s, fill, r, border_radius=int(radius * SS))
    return _down(s, w, h)


def _soft(w, h, pad, radius, colour, alpha):
    small = 2
    s = pygame.Surface(((w + 2 * pad) // small + 1, (h + 2 * pad) // small + 1), pygame.SRCALPHA)
    s.fill((*colour, 0))
    steps = max(2, pad // small + 1)
    for i in range(steps):
        t = (i + 1) / steps
        inset = i
        r = s.get_rect().inflate(-2 * inset, -2 * inset)
        if r.w > 0 and r.h > 0:
            pygame.draw.rect(s, (*colour, int(alpha * t * t)), r, border_radius=max(1, (radius + pad) // small - i))
    return pygame.transform.smoothscale(s, (w + 2 * pad, h + 2 * pad))


@lru_cache(maxsize=64)
def shadow(w, h, pad, radius):
    return _soft(w, h, pad, radius, (0, 0, 0), 120)


@lru_cache(maxsize=64)
def glow(w, h, pad, radius, colour):
    return _soft(w, h, pad, radius, colour, 235)


def _mask_round(s, radius):
    m = rounded(s.get_width(), s.get_height(), radius, (255, 255, 255, 255))
    s.blit(m, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    return s


def _vgrad(w, h, top, bottom):
    strip = pygame.Surface((1, 32))
    for y in range(32):
        strip.set_at((0, y), mix(top, bottom, y / 31))
    return pygame.transform.smoothscale(strip, (int(w), int(h)))


@lru_cache(maxsize=4)
def felt(w, h):
    """Green baize with a soft pool of lamplight and a little weave."""
    small = pygame.Surface((64, 36))
    for y in range(36):
        for x in range(64):
            d = math.hypot((x - 24) / 46, (y - 16) / 30)
            small.set_at((x, y), mix(FELT_LIGHT, FELT_DARK, d))
    s = pygame.transform.smoothscale(small, (w, h))
    rng = random.Random(4)
    tile = pygame.Surface((160, 160), pygame.SRCALPHA)
    for y in range(160):
        for x in range(160):
            v = rng.randint(0, 11)
            tile.set_at((x, y), (255, 255, 255, v) if rng.random() < .5 else (0, 0, 0, v + 4))
    for y in range(0, h, 160):
        for x in range(0, w, 160):
            s.blit(tile, (x, y))
    return s


# ------------------------ Gems ------------------------

def _ring(n, rx, ry, phase=0.0):
    return [(math.cos(phase + 2 * math.pi * i / n) * rx, math.sin(phase + 2 * math.pi * i / n) * ry) for i in range(n)]


# Each colour has its own cut, so gems can be told apart without colour vision.
_CUTS = {
    "sapphire": (_ring(12, .96, .96, math.pi / 12), .56),
    "ruby": (_ring(6, .92, 1.0, math.pi / 6), .56),
    "emerald": ([(-.42, -.98), (.42, -.98), (.76, -.64), (.76, .64), (.42, .98), (-.42, .98), (-.76, .64), (-.76, -.64)], .60),
    "onyx": ([(0, -1.0), (.24, -.8), (.8, -.24), (1.0, 0), (.8, .24), (.24, .8), (0, 1.0), (-.24, .8), (-.8, .24),
              (-1.0, 0), (-.8, -.24), (-.24, -.8)], .52),
}


def _draw_gem(s, name, cx, cy, r):
    dark, body, light = GEM_TONES[name]
    P = lambda p: (cx + p[0] * r, cy + p[1] * r)

    def facet(pts, shade):
        c = mix(dark, body, shade * 2) if shade < .5 else mix(body, light, shade * 2 - 1)
        pygame.draw.polygon(s, c, [P(p) for p in pts])

    if name == "gold":
        pygame.draw.circle(s, dark, (cx, cy), r * .96)
        pygame.draw.circle(s, body, (cx, cy), r * .86)
        pygame.draw.circle(s, mix(dark, body, .45), (cx, cy), r * .70)
        pygame.draw.circle(s, mix(body, light, .25), (cx, cy), r * .64)
        crown = [(-.42, .30), (-.50, -.24), (-.22, .02), (0, -.40), (.22, .02), (.50, -.24), (.42, .30)]
        pygame.draw.polygon(s, dark, [P(p) for p in crown])
        for x, y in ((-.50, -.26), (0, -.42), (.50, -.26)):
            pygame.draw.circle(s, dark, P((x, y)), r * .08)
        return

    if name == "diamond":  # side-on brilliant
        top, mid, tip = -.68, -.18, .94
        t = [(-.56, top), (-.18, top), (.18, top), (.56, top)]
        g = [(-1.0, mid), (-.42, mid), (0.0, mid), (.42, mid), (1.0, mid)]
        facet([t[0], g[0], g[1]], .62)
        facet([t[0], t[1], g[1]], .95)
        facet([t[1], g[1], g[2]], .74)
        facet([t[1], t[2], g[2]], 1.0)
        facet([t[2], g[2], g[3]], .60)
        facet([t[2], t[3], g[3]], .78)
        facet([t[3], g[3], g[4]], .40)
        for i, shade in enumerate((.70, .92, .46, .22)):
            facet([g[i], g[i + 1], (0, tip)], shade)
        pygame.draw.lines(s, dark, True, [P(p) for p in (t[0], t[3], g[4], (0, tip), g[0])], max(1, int(r * .05)))
        return

    outer, k = _CUTS[name]
    inner = [(x * k, y * k) for x, y in outer]
    n = len(outer)
    for i in range(n):
        a, b, c, d = outer[i], outer[(i + 1) % n], inner[(i + 1) % n], inner[i]
        ang = math.atan2(a[1] + b[1], a[0] + b[0])
        lit = .5 + .5 * math.cos(ang - math.radians(-125))
        facet([a, b, c, d], .10 + .66 * lit)
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        facet([m, c, d], .20 + .66 * lit)
    facet(inner, .56)
    facet([p for p in inner if p[0] - p[1] <= .02] or inner, .70)       # sheen across the table
    pygame.draw.polygon(s, dark, [P(p) for p in outer], max(1, int(r * .05)))
    pygame.draw.circle(s, light, P((-.24, -.28)), max(1, r * .07))


@lru_cache(maxsize=256)
def gem(name, size):
    s = _canvas(size, size, GEM_TONES[name][0])
    c = size * SS / 2
    _draw_gem(s, name, c, c, c * .94)
    return _down(s, size, size)


@lru_cache(maxsize=128)
def token(name, size, with_gem=True):
    """Chunky gem token. Without the gem the centre is plain, ready for a number."""
    dark, body, light = GEM_TONES[name]
    s = _canvas(size, size, dark)
    c = size * SS / 2
    pygame.draw.circle(s, mix(dark, (0, 0, 0), .35), (c, c), c * .99)
    pygame.draw.circle(s, body, (c, c), c * .94)
    for i in range(8):
        a = 2 * math.pi * i / 8 + math.pi / 8
        w = .16
        pts = [(c + math.cos(a + d) * c * q, c + math.sin(a + d) * c * q) for d, q in ((-w, .94), (w, .94), (w * .9, .76), (-w * .9, .76))]
        pygame.draw.polygon(s, IVORY if name != "diamond" else (120, 138, 164), pts)
    pygame.draw.circle(s, dark, (c, c), c * .75)
    pygame.draw.circle(s, mix(dark, body, .55 if name != "diamond" else .8), (c, c), c * .69)
    if with_gem:
        _draw_gem(s, name, c, c, c * .50)
    return _down(s, size, size)


# ------------------------ Card scenes ------------------------

# sky top, sky bottom, far, near, lamplight
_SCENES = {
    "diamond":  ((122, 146, 176), (238, 226, 214), (150, 164, 186), (70, 84, 108), (255, 246, 214)),
    "sapphire": ((14, 30, 84), (92, 146, 206), (44, 78, 146), (12, 26, 66), (255, 226, 160)),
    "emerald":  ((22, 82, 74), (196, 214, 150), (58, 128, 98), (12, 54, 44), (255, 236, 160)),
    "ruby":     ((84, 16, 42), (246, 150, 88), (156, 50, 58), (62, 14, 32), (255, 224, 150)),
    "onyx":     ((20, 18, 32), (112, 98, 122), (62, 56, 76), (18, 16, 26), (255, 196, 104)),
}


def _ridge(s, rng, colour, base, height, steps):
    w, h = s.get_size()
    pts = [(0, h)]
    for i in range(steps + 1):
        up = height * (rng.uniform(.55, 1.0) if i % 2 else rng.uniform(.0, .45))
        pts.append((w * i / steps, h * (base - up)))
    pygame.draw.polygon(s, colour, pts + [(w, h)])
    return pts[1:]


def _mine(s, rng, pal, bonus):
    w, h = s.get_size()
    _, bottom, far, near, lamp = pal
    _ridge(s, rng, mix(far, bottom, .45), .62, .30, 6)
    _ridge(s, rng, far, .74, .28, 5)
    _ridge(s, rng, near, .90, .26, 4)
    cx, base = w * rng.uniform(.56, .68), h * .93
    mw, mh = w * .34, h * .27
    ground = mix(near, (0, 0, 0), .25)
    pygame.draw.ellipse(s, near, (cx - mw * 1.3, base - mh * 1.45, mw * 2.6, mh * 2.4))
    pygame.draw.rect(s, ground, (0, base, w, h))
    pygame.draw.rect(s, (12, 10, 12), (cx - mw / 2, base - mh, mw, mh))
    timber = mix((120, 78, 44), near, .25)
    t = w * .035
    for x in (cx - mw / 2, cx + mw / 2 - t):
        pygame.draw.rect(s, timber, (x, base - mh, t, mh))
    pygame.draw.rect(s, timber, (cx - mw / 2 - t, base - mh - t, mw + 2 * t, t * 1.4))
    ly = base - mh * .62
    for r, a in ((.17, 40), (.11, 70), (.06, 130)):
        halo = pygame.Surface((int(w * r * 2), int(w * r * 2)), pygame.SRCALPHA)
        pygame.draw.circle(halo, (*lamp, a), halo.get_rect().center, w * r)
        s.blit(halo, halo.get_rect(center=(cx, ly)))
    pygame.draw.circle(s, lamp, (cx, ly), w * .022)
    for dx, r in ((-.17, .055), (.0, .07), (.15, .05)):
        _draw_gem(s, bonus, cx + dx * w * rng.uniform(.7, 1.1), base - w * r * .5, w * r)


def _ship(s, x, y, size, hull, sail):
    pygame.draw.polygon(s, hull, [(x - size, y - size * .22), (x + size * 1.05, y - size * .34), (x + size * .74, y + size * .16), (x - size * .72, y + size * .16)])
    for mx, mh, mw in ((-.42, 1.15, .36), (.12, 1.45, .44), (.60, .95, .28)):
        bx = x + mx * size
        pygame.draw.line(s, hull, (bx, y - size * .2), (bx, y - size * (mh + .18)), max(1, int(size * .05)))
        for k in range(2):
            top, bot = y - size * (mh - k * mh * .42), y - size * (mh * .62 - k * mh * .42 + .04)
            half = size * mw * (.36 + .16 * k)
            pygame.draw.polygon(s, mix(sail, hull, .10 * k), [(bx - half, top), (bx + half, top), (bx + half * 1.32, (top + bot) / 2), (bx + half, bot), (bx - half, bot), (bx - half * .72, (top + bot) / 2)])


def _trade(s, rng, pal, bonus):
    w, h = s.get_size()
    top, bottom, far, near, lamp = pal
    _ridge(s, rng, mix(far, bottom, .5), .66, .14, 7)
    sea = h * .64
    pygame.draw.rect(s, mix(far, near, .25), (0, sea, w, h))
    for i in range(34):
        y = sea + (h - sea) * (i / 34) ** 1.3
        x, ln = rng.uniform(0, w), w * rng.uniform(.05, .2)
        pygame.draw.line(s, mix(far, lamp, rng.uniform(.1, .5)), (x, y), (x + ln, y), max(1, int(h * .003)))
    _ship(s, w * rng.uniform(.12, .22), sea + h * .02, w * .07, mix(far, near, .5), mix(bottom, far, .3))
    _ship(s, w * rng.uniform(.60, .66), h * .80, w * .25, mix(near, (0, 0, 0), .2), mix(IVORY, GEM_TONES[bonus][1], .30))
    pygame.draw.rect(s, mix(near, far, .15), (0, h * .86, w, h))


def _city(s, rng, pal, bonus):
    w, h = s.get_size()
    _, bottom, far, near, lamp = pal

    def row(colour, base, lo, hi, lit):
        x = -w * .04
        while x < w:
            bw, bh = w * rng.uniform(.09, .17), h * rng.uniform(lo, hi)
            y = h * base - bh
            pygame.draw.rect(s, colour, (x, y, bw + 1, h - y))
            style = rng.randrange(4)
            if style == 0:
                pygame.draw.polygon(s, colour, [(x, y), (x + bw / 2, y - bw * 1.1), (x + bw, y)])
            elif style == 1:
                pygame.draw.ellipse(s, colour, (x, y - bw * .55, bw, bw * 1.1))
                pygame.draw.line(s, colour, (x + bw / 2, y - bw * .9), (x + bw / 2, y), max(1, int(w * .008)))
            elif style == 2:
                for k in range(3):
                    pygame.draw.rect(s, colour, (x + bw * k * .4, y - bw * .16, bw * .2, bw * .2))
            if lit:
                for wy in range(int(y + h * .02), int(h * base), max(3, int(h * .035))):
                    for k in (.28, .62):
                        if rng.random() < .42:
                            pygame.draw.rect(s, lamp, (x + bw * k, wy, w * .018, h * .014))
            x += bw

    row(mix(far, bottom, .45), .72, .10, .30, False)
    row(far, .84, .10, .28, False)
    cx, base, r = w * .60, h * .66, w * .19      # cathedral dome
    stone = mix(near, far, .30)
    pygame.draw.rect(s, stone, (cx - r * 1.15, base, r * 2.3, h))
    pygame.draw.ellipse(s, mix(GEM_TONES[bonus][1], near, .25), (cx - r, base - r * 1.25, r * 2, r * 2.5))
    pygame.draw.rect(s, stone, (cx - r * 1.15, base, r * 2.3, h))
    pygame.draw.rect(s, stone, (cx - r * .16, base - r * 1.62, r * .32, r * .45))
    pygame.draw.line(s, stone, (cx, base - r * 2.1), (cx, base - r * 1.5), max(1, int(w * .012)))
    for k in range(-2, 3):
        pygame.draw.rect(s, lamp, (cx + k * r * .42 - r * .07, base + r * .22, r * .14, r * .40), border_top_left_radius=int(r * .07), border_top_right_radius=int(r * .07))
    row(near, .98, .06, .17, True)


def _scene(w, h, tier, bonus, seed):
    W, H = w * 2, h * 2
    rng = random.Random(seed)
    pal = _SCENES[bonus]
    s = _vgrad(W, H * .8, pal[0], pal[1]).copy()
    full = pygame.Surface((W, H))
    full.fill(pal[1])
    full.blit(s, (0, 0))
    sx, sy, sr = W * rng.uniform(.22, .5), H * rng.uniform(.30, .40), W * .10
    halo = pygame.Surface((W, H), pygame.SRCALPHA)
    for i in range(6):
        pygame.draw.circle(halo, (*pal[4], 18), (sx, sy), sr * (3.0 - i * .35))
    full.blit(halo, (0, 0))
    pygame.draw.circle(full, mix(pal[4], pal[1], .15), (sx, sy), sr)
    {1: _mine, 2: _trade, 3: _city}[tier](full, rng, pal, bonus)
    return pygame.transform.smoothscale(full, (w, h)).convert_alpha()


def font_names(kind, bold):
    names = {
        "display": "palatinolinotype,palatino,bookantiqua,urwpalladiol,georgia,dejavuserif",
        # Segoe UI has a real bold; its semibold only gets a smeared synthetic one.
        "body": ("" if bold else "segoeuisemibold,") + "segoeui,helveticaneue,helvetica,arial,dejavusans",
    }
    return names[kind]


@lru_cache(maxsize=128)
def font(kind, px, bold=False):
    return pygame.font.SysFont(font_names(kind, bold), max(6, int(px)), bold=bold)


def outlined(txt, fnt, colour, edge, width):
    """Text with a dark edge so it reads on any artwork."""
    face, back = fnt.render(txt, True, colour), fnt.render(txt, True, edge)
    s = pygame.Surface((face.get_width() + 2 * width, face.get_height() + 2 * width), pygame.SRCALPHA)
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if dx * dx + dy * dy <= width * width + 1:
                s.blit(back, (width + dx, width + dy))
    s.blit(face, (width, width))
    return s


def _costs(s, items, x, bottom, row, size, k):
    """Stack of gem + number, growing upwards."""
    if not items:
        return
    y = bottom - row * len(items)
    plate = rounded(int(size * 2.25), int(row * len(items) + 8 * k), int(8 * k), (14, 13, 18, 178))
    s.blit(plate, (x, y - 4 * k))
    f = font("body", size * .98, True)
    for name, n in items:
        s.blit(gem(name, int(size)), (x + 5 * k, y + (row - size) / 2))
        t = f.render(str(n), True, IVORY)
        s.blit(t, t.get_rect(center=(x + size * 1.72, y + row / 2)))
        y += row


@lru_cache(maxsize=512)
def card_face(w, h, tier, bonus, points, cost, seed):
    """cost: tuple of (gem, n) pairs."""
    k = w / 140
    s = _scene(w, h, tier, bonus, seed)
    band = pygame.Surface((w, int(42 * k)), pygame.SRCALPHA)
    band.fill((*mix(GEM_TONES[bonus][0], (0, 0, 0), .25 if bonus != "diamond" else .45), 178))
    s.blit(band, (0, 0))
    if points:
        t = outlined(str(points), font("display", 38 * k, True), (255, 248, 226), INK, max(1, round(1.4 * k)))
        s.blit(t, t.get_rect(midleft=(9 * k, 22 * k)))
    g = gem(bonus, int(34 * k))
    s.blit(g, g.get_rect(midright=(w - 7 * k, 21 * k)))
    for i in range(tier):
        pygame.draw.circle(s, BRASS, (w - (11 + 9 * i) * k, h - 11 * k), max(1, 3 * k))
    _costs(s, cost, int(6 * k), int(h - 9 * k), 25 * k, 21 * k, k)
    s = _mask_round(s, int(10 * k))
    frame = _canvas(w, h, IVORY)
    pygame.draw.rect(frame, IVORY, frame.get_rect(), max(SS, int(2.6 * k * SS)), border_radius=int(10 * k * SS))
    s.blit(_down(frame, w, h), (0, 0))
    return s


_BACKS = {1: (34, 96, 74), 2: (150, 98, 34), 3: (38, 62, 124)}


@lru_cache(maxsize=16)
def card_back(w, h, tier):
    k = w / 140
    base = _BACKS[tier]
    s = _canvas(w, h, IVORY)
    W, H = s.get_size()
    q = k * SS
    pygame.draw.rect(s, IVORY, (0, 0, W, H), border_radius=int(10 * q))
    pygame.draw.rect(s, mix(base, (0, 0, 0), .25), (3 * q, 3 * q, W - 6 * q, H - 6 * q), border_radius=int(8 * q))
    line = mix(base, IVORY, .22)
    clip = pygame.Rect(9 * q, 9 * q, W - 18 * q, H - 18 * q)
    s.set_clip(clip)
    step = 17 * q
    for i in range(-14, 24):
        pygame.draw.line(s, line, (i * step, 0), (i * step + H, H), max(1, int(1.1 * q)))
        pygame.draw.line(s, line, (i * step, H), (i * step + H, 0), max(1, int(1.1 * q)))
    s.set_clip(None)
    pygame.draw.rect(s, BRASS, clip, max(1, int(1.4 * q)), border_radius=int(4 * q))
    pygame.draw.circle(s, mix(base, (0, 0, 0), .45), (W / 2, H / 2), 38 * q)
    pygame.draw.circle(s, BRASS, (W / 2, H / 2), 38 * q, max(1, int(1.6 * q)))
    for i in range(tier):
        pygame.draw.circle(s, BRASS, (W / 2 + (i - (tier - 1) / 2) * 13 * q, H - 24 * q), 4 * q)
    return _down(s, w, h)


# ------------------------ Nobles ------------------------

_SKIN = [(238, 204, 176), (222, 178, 142), (190, 138, 100), (142, 96, 68), (104, 70, 52)]
_HAIR = [(52, 34, 26), (110, 66, 34), (178, 128, 66), (30, 26, 28), (178, 170, 162)]
_CLOTH = [(122, 26, 44), (28, 58, 112), (36, 88, 66), (86, 44, 104), (44, 42, 52), (158, 104, 34)]
_WALL = [(92, 66, 52), (56, 70, 80), (70, 78, 58), (88, 58, 66), (66, 60, 82)]


def _portrait(w, h, seed):
    s = pygame.Surface((w * SS, h * SS), pygame.SRCALPHA)
    W, H = s.get_size()
    rng = random.Random(seed)
    skin, hair, cloth, wall = rng.choice(_SKIN), rng.choice(_HAIR), rng.choice(_CLOTH), rng.choice(_WALL)
    s.blit(_vgrad(W, H, mix(wall, IVORY, .30), mix(wall, (0, 0, 0), .35)), (0, 0))
    cx, cy, r = W * .5, H * .47, H * .165
    style = seed % 5
    trim = BRASS
    E = lambda c, x, y, rx, ry: pygame.draw.ellipse(s, c, (cx + x * r - rx * r, cy + y * r - ry * r, 2 * rx * r, 2 * ry * r))
    G = lambda c, pts: pygame.draw.polygon(s, c, [(cx + x * r, cy + y * r) for x, y in pts])
    if style in (1, 3):                                   # long hair behind
        E(hair, 0, .35, 1.28, 1.55)
    E(cloth, 0, 3.35, 2.35, 1.95)                          # shoulders
    G(mix(cloth, (0, 0, 0), .3), [(-.5, 1.5), (.5, 1.5), (.18, 4), (-.18, 4)])
    pygame.draw.line(s, trim, (cx - 1.5 * r, cy + 2.0 * r), (cx, cy + 2.9 * r), max(1, int(.13 * r)))
    pygame.draw.line(s, trim, (cx + 1.5 * r, cy + 2.0 * r), (cx, cy + 2.9 * r), max(1, int(.13 * r)))
    pygame.draw.circle(s, trim, (cx, cy + 2.95 * r), .24 * r)
    G(mix(skin, (0, 0, 0), .16), [(-.38, .6), (.38, .6), (.44, 1.7), (-.44, 1.7)])
    if style in (0, 1, 4):                                 # pleated ruff
        for i in range(13):
            a = math.pi * i / 12
            E(IVORY if i % 2 else (216, 208, 192), math.cos(a) * 1.15, 1.32 + math.sin(a) * .30, .30, .30)
    else:                                                  # fur collar
        for i in range(9):
            E((232, 226, 214), (i - 4) * .36, 1.62 + .035 * (i - 4) ** 2 * -1 + .3, .30, .30)
    E(skin, 0, 0, .86, 1.06)                               # face
    shade = mix(skin, (60, 20, 20), .20)
    G(shade, [(.02, -.18), (.20, .34), (.0, .36)])
    for x in (-.34, .34):
        E((40, 30, 30), x, -.10, .09, .08)
        pygame.draw.line(s, mix(hair, (0, 0, 0), .2), (cx + (x - .17) * r, cy - .31 * r), (cx + (x + .17) * r, cy - .33 * r), max(1, int(.07 * r)))
    pygame.draw.line(s, mix(skin, (150, 30, 40), .55), (cx - .19 * r, cy + .58 * r), (cx + .19 * r, cy + .58 * r), max(1, int(.09 * r)))
    if style in (0, 2):                                    # beard
        G(hair, [(-.84, .12), (-.52, .40), (-.26, .42), (0, .46), (.26, .42), (.52, .40), (.84, .12), (.58, .96), (0, 1.42), (-.58, .96)])
        pygame.draw.line(s, mix(skin, (150, 30, 40), .55), (cx - .19 * r, cy + .66 * r), (cx + .19 * r, cy + .66 * r), max(1, int(.09 * r)))
    G(hair, [(-.92, .02), (-.86, -.66), (-.4, -1.12), (.4, -1.12), (.86, -.66), (.92, .02), (.66, -.46), (0, -.62), (-.66, -.46)])
    if style in (0, 3):                                    # crown
        G(trim, [(-.86, -.70), (-.98, -1.62), (-.48, -1.18), (0, -1.80), (.48, -1.18), (.98, -1.62), (.86, -.70)])
        G(mix(trim, (0, 0, 0), .3), [(-.86, -.70), (-.88, -.88), (.88, -.88), (.86, -.70)])
        for x, y in ((-.98, -1.62), (0, -1.80), (.98, -1.62)):
            E((200, 34, 52), x, y, .13, .13)
    elif style in (1, 4):                                  # feathered beret
        E(mix(cloth, (0, 0, 0), .15), .06, -1.02, 1.28, .52)
        E(trim, -.72, -.96, .15, .15)
        G(IVORY, [(-.70, -1.0), (.1, -1.96), (1.22, -1.72), (.5, -1.42), (-.3, -1.05)])
    else:                                                  # jewelled cap
        E(mix(cloth, IVORY, .10), 0, -.94, .96, .60)
        G(trim, [(-.95, -.66), (.95, -.66), (.92, -.86), (-.92, -.86)])
    return _down(s, w, h)


@lru_cache(maxsize=64)
def noble_face(w, h, points, reqs, seed):
    k = h / 120
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    s.fill((58, 44, 40, 255))
    side = int(48 * k)
    s.blit(_portrait(w - side, h, seed), (side, 0))
    strip = pygame.Surface((side, h))
    strip.fill((236, 224, 198))
    s.blit(strip, (0, 0))
    t = font("display", 32 * k, True).render(str(points), True, INK)
    s.blit(t, t.get_rect(center=(side / 2, 20 * k)))
    f = font("body", 17 * k, True)
    y = h - 18 * k - 24 * k * (len(reqs) - 1)
    for name, n in reqs:
        g = gem(name, int(20 * k))
        s.blit(g, g.get_rect(center=(15 * k, y)))
        t = f.render(str(n), True, INK)
        s.blit(t, t.get_rect(center=(34 * k, y)))
        y += 24 * k
    s = _mask_round(s, int(9 * k))
    frame = _canvas(w, h, BRASS)
    pygame.draw.rect(frame, BRASS, frame.get_rect(), max(SS, int(2.4 * k * SS)), border_radius=int(9 * k * SS))
    s.blit(_down(frame, w, h), (0, 0))
    return s
