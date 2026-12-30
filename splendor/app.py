# app.py
"""Game window: start menu, interactive play against people or bots, and the replay viewer."""
import copy
import pickle
import sys

import pygame

from splendor import assets as A
from splendor import ui_components as ui
from splendor.assets import BRASS, INK, IVORY
from splendor.bots import make_bot
from splendor.engine import (GEM_ORDER, GEM_ORDER_WITH_GOLD, LOW, apply_move, card_cost_lc, check_all_available_moves,
                    compute_winner, player_can_afford, purchased_card_count, row_to_table_and_deck, _norm)
from splendor.game_state import GameState
from splendor.loader import load_initial_state
from splendor.move_parser import parse_move
from splendor.ui_components import BAD, GOOD, LH, LW, MUTED, TRAY, Scene, View

FPS = 60
BOT_DELAY = {"Slow": 1700, "Normal": 950, "Fast": 250}
SEAT_LABEL = {"human": "Human", "easy": "Easy AI", "medium": "Medium AI", "hard": "Hard AI"}
CONFIRM_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)


# ------------------------ Window ------------------------

class Window:
    def __init__(self):
        if sys.platform == "win32":  # otherwise Windows stretches the window and blurs it
            try:
                import ctypes
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass
        pygame.init()
        pygame.display.set_caption("Splendor")
        # Which monitor the window lands on is only known once it is open,
        # so start with a size that fits all of them.
        sizes = [self.fit(i) for i in range(len(pygame.display.get_desktop_sizes()))]
        self.size, self.fullscreen = min(sizes), False
        self.view, self.cursor = View(), None
        self.clock = pygame.time.Clock()
        self._open()
        self.fit_monitor()
        pygame.display.set_icon(A.gem("ruby", 32))

    @staticmethod
    def fit(monitor):
        """Comfortable window size for a monitor, leaving room for the title and task bars."""
        return Window.fit_size(*pygame.display.get_desktop_sizes()[monitor])

    @staticmethod
    def fit_size(dw, dh):
        k = min(dw * .92 / LW, dh * .86 / LH)
        return int(LW * k), int(LH * k)

    def fit_monitor(self):
        """
        Resize to suit the monitor the window is on, and centre it there.
        Uses the Windows API: pygame's own (_sdl2.Window) is experimental and crashes.
        Elsewhere the window keeps the size that fits every monitor.
        """
        if pygame.display.get_driver() != "windows":
            return
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("full", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]

        user32 = ctypes.WinDLL("user32")
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MonitorInfo)]
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [wintypes.UINT]

        info = MonitorInfo(size=ctypes.sizeof(MonitorInfo))
        monitor = user32.MonitorFromWindow(pygame.display.get_wm_info()["window"], 2)   # nearest
        if not user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            return
        self.size = self.fit_size(info.full.right - info.full.left, info.full.bottom - info.full.top)
        self._open()
        hwnd, r, work = pygame.display.get_wm_info()["window"], wintypes.RECT(), info.work
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        x = (work.left + work.right - (r.right - r.left)) // 2
        y = (work.top + work.bottom - (r.bottom - r.top)) // 2
        user32.SetWindowPos(hwnd, None, x, y, 0, 0, 0x0001 | 0x0004 | 0x0010)     # move only

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._open()

    def _open(self):
        if self.fullscreen:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            screen = pygame.display.set_mode(self.size, pygame.RESIZABLE)
        self.view.attach(screen)

    def events(self):
        """Events for the current screen; window handling is dealt with here."""
        self.clock.tick(FPS)
        out = []
        for e in pygame.event.get():
            if e.type == pygame.VIDEORESIZE:
                if not self.fullscreen:
                    self.size = (e.w, e.h)
                self.view.attach(pygame.display.get_surface())
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_F11:
                self.toggle_fullscreen()
            elif e.type == pygame.WINDOWDISPLAYCHANGED and not self.fullscreen:
                dw, dh = pygame.display.get_desktop_sizes()[e.display_index]
                w, h = pygame.display.get_window_size()
                if w > dw or h > dh:        # dragged to a smaller monitor
                    self.fit_monitor()
            else:
                out.append(e)
        self.view.set_mouse(pygame.mouse.get_pos())
        return out

    def flip(self):
        kind, _ = self.view.pick()
        cursor = pygame.SYSTEM_CURSOR_HAND if kind else pygame.SYSTEM_CURSOR_ARROW
        if cursor != self.cursor:
            self.cursor = cursor
            try:
                pygame.mouse.set_cursor(cursor)
            except pygame.error:
                pass    # no system cursors here; the default one is fine
        pygame.display.flip()


# ------------------------ Describing moves ------------------------

def _join(parts):
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _target_card(state, target):
    row, col = target
    if row == "R":
        return state.players[state.active_idx].reserved[col]
    return row_to_table_and_deck(state, row)[0][col]


def _card_name(card):
    n = card.victoryPoints
    pts = f", {n} point{'' if n == 1 else 's'}" if n else ""
    return f"{_norm(card.gemType)} card (level {card.rank}{pts})"


def _article(card):
    return "an" if _norm(card.gemType) in ("emerald", "onyx") else "a"


def describe(state, move):
    """What the active player is about to do, in words."""
    kind, payload = move
    if kind == "TAKE_3":
        return "took " + _join(_norm(g) for g in payload)
    if kind == "TAKE_2":
        return f"took 2 {_norm(payload)}"
    if kind in ("BUY", "FORCE_BUY"):
        return f"bought {_article(_target_card(state, payload))} {_card_name(_target_card(state, payload))}" + (" from reserve" if payload[0] == "R" else "")
    if kind == "RESERVE":
        return f"reserved {_article(_target_card(state, payload))} {_card_name(_target_card(state, payload))}"
    return "passed" if kind == "SKIP" else "set their tokens"


def payment(player, card):
    """(tokens to pay, coloured tokens missing after using all gold)."""
    pay, gold = {}, 0
    for g, n in card_cost_lc(card).items():
        need = max(0, n - player.bonuses.get(g, 0))
        have = min(need, player.tokens.get(g, 0))
        if have:
            pay[g] = have
        gold += need - have
    missing = max(0, gold - player.tokens.get("gold", 0))
    if gold - missing:
        pay["gold"] = gold - missing
    return pay, missing


# ------------------------ Animation ------------------------

class Flight:
    """A token or card travelling across the table."""

    def __init__(self, draw, start, end, delay=0, dur=420, reveals=None):
        self.draw, self.a, self.b = draw, start, end
        self.t0, self.dur, self.reveals = pygame.time.get_ticks() + delay, dur, reveals

    def step(self, now):
        """Draw at the current position; returns True once finished."""
        t = (now - self.t0) / self.dur
        if t >= 1:
            return True
        if t >= 0:
            e = 1 - (1 - t) ** 3
            self.draw([p + (q - p) * e for p, q in zip(self.a, self.b)])
        return False


# ------------------------ Game ------------------------

class Game:
    def __init__(self, win: Window, state: GameState, seats, speed="Normal"):
        self.win, self.v, self.state = win, win.view, state
        self.seats, self.delay = seats, BOT_DELAY[speed]
        humans = seats.count("human")
        self.names = []
        for i, kind in enumerate(seats):
            if kind == "human":
                self.names.append("You" if humans == 1 else f"Player {i + 1}")
            else:
                label = SEAT_LABEL[kind]
                self.names.append(label if seats.count(kind) == 1 else f"{label} {seats[:i + 1].count(kind)}")
        for p, name in zip(state.players, self.names):
            p.name = name
        kinds = {k: make_bot(k) for k in set(seats) - {"human"}}
        self.bots = [kinds.get(k) for k in seats]
        self.scene = Scene(self.names)
        self.turn = 0
        self.flights, self.undo_stack = [], []
        self.note, self.note_colour, self.note_until = "", IVORY, 0
        self.discard = None         # {"move", "tokens", "back"} while choosing tokens to return
        self.command = None         # text being typed after "/"
        self.help = self.look = False
        self.paused_at = None      # tick when the pause menu was opened
        self.bot_at = pygame.time.get_ticks() + 700

    # --- helpers ---
    @property
    def human_turn(self):
        return not self.state.game_over and self.seats[self.state.active_idx] == "human"

    def say(self, msg, colour=IVORY, ms=3200):
        self.note, self.note_colour, self.note_until = msg, colour, pygame.time.get_ticks() + ms

    def clear(self):
        self.scene.selected, self.scene.picks, self.discard = None, [], None

    def gem_move(self):
        """The engine move for the gems picked so far, or None if incomplete."""
        picks = self.scene.picks
        if len(picks) == 2 and picks[0] == picks[1]:
            return "TAKE_2", picks[0][0].upper()
        if len(picks) == 3:
            return "TAKE_3", tuple(g[0].upper() for g in GEM_ORDER if g in picks)
        return None

    # --- making moves ---
    def play(self, move, returns=None):
        """Apply a move, record it and animate it. Returns True if it was accepted."""
        st, who = self.state, self.state.active_idx
        kind, payload = move
        if kind == "TAKE_3":
            move = kind, payload = kind, tuple(sorted(payload, key=lambda g: GEM_ORDER.index(LOW[g])))
        if kind not in ("SET_COINS", "FORCE_BUY", "SKIP") and move not in check_all_available_moves(st):
            before = copy.deepcopy(st)
            self.say(apply_move(before, move), BAD)     # engine's reason, on a throwaway copy
            return False
        if self.seats[who] == "human":
            self.undo_stack.append((copy.deepcopy(st), list(self.scene.log), dict(self.scene.last), self.turn))
        old = copy.copy(st)
        old.players = copy.deepcopy(st.players)
        old_bank, old_nobles = dict(st.bank), [n.playerVisited for n in st.nobles]
        was_endgame = st.endgame
        try:
            line = describe(st, move)
            card = _target_card(st, payload) if kind in ("BUY", "RESERVE", "FORCE_BUY") else None
            msg = apply_move(st, move, returns)
        except (ValueError, IndexError) as e:
            if self.seats[who] == "human":
                self.undo_stack.pop()
            self.say(str(e), BAD)
            return False
        if msg.startswith("Invalid"):
            self.undo_stack.pop()
            self.say(msg, BAD)
            return False

        self.animate(who, kind, payload, card, old.players[who], old_bank)
        gained = self.expected_gain(kind, payload, old_bank)
        back = {g: old.players[who].tokens[g] + gained.get(g, 0) - st.players[who].tokens[g] for g in GEM_ORDER_WITH_GOLD}
        if gained and any(n > 0 for n in back.values()):
            line += ", returned " + _join(f"{n} {g}" for g, n in back.items() if n > 0)
        for noble, was in zip(st.nobles, old_nobles):
            if noble.playerVisited != was:
                line += f" and a noble visited (+{noble.victoryPoints})"
                self.say(f"A noble visits {self.names[who]}: +{noble.victoryPoints} points", BRASS, 4500)
        self.scene.last[who] = line[0].upper() + line[1:]
        self.scene.log.append((who, line))
        if st.endgame and not was_endgame and not st.game_over:
            self.say(f"{self.names[who]} reached 15 points. This is the final round.", BRASS, 6000)
        self.clear()
        self.turn += 1
        self.look = False
        self.bot_at = pygame.time.get_ticks() + self.delay
        return True

    @staticmethod
    def expected_gain(kind, payload, bank):
        if kind == "TAKE_3":
            return {_norm(g): 1 for g in payload}
        if kind == "TAKE_2":
            return {_norm(payload): 2}
        if kind == "RESERVE" and bank.get("gold", 0) > 0:
            return {"gold": 1}
        return {}

    def animate(self, who, kind, payload, card, before, old_bank):
        v, st = self.v, self.state

        def token(gem):
            return lambda p: ui.draw_token(v, gem, p[0], p[1], p[2])

        if kind in ("TAKE_2", "TAKE_3", "RESERVE", "BUY"):
            i = 0
            for g in GEM_ORDER_WITH_GOLD:
                for _ in range(abs(st.bank[g] - old_bank[g])):
                    bank, purse = (*ui.bank_centre(g), 84), (*ui.wallet_centre(who, g), 42)
                    a, b = (bank, purse) if st.bank[g] < old_bank[g] else (purse, bank)
                    self.flights.append(Flight(token(g), a, b, delay=70 * i))
                    i += 1
        if card is None:
            return
        row, col = payload
        start = ui.reserve_rect(who, col) if row == "R" else ui.slot_rect(row, col)
        end, reveals = ui.player_rect(who), None
        end = pygame.Rect(end.x + 20, end.y + 60, 66, 92)
        if kind == "RESERVE":
            slot = len(st.players[who].reserved) - 1
            end, reveals = ui.reserve_rect(who, slot), ("R", who, slot)

        def moving(c):
            face = ui.card_image(v, c)
            return lambda p: v.blit(pygame.transform.smoothscale(face, (v.px(p[2]), v.px(p[3]))), p[0], p[1])

        self.fly(Flight(moving(card), tuple(start), tuple(end), dur=480, reveals=reveals))
        if row != "R":
            table, _, tier = row_to_table_and_deck(st, row)
            if col < len(table) and len(table) == 4:
                back = A.card_back(v.px(ui.CARD_W), v.px(ui.CARD_H), tier)
                self.fly(Flight(lambda p: v.blit(back, p[0], p[1]), tuple(ui.slot_rect(row, -1)),
                                tuple(ui.slot_rect(row, col)), delay=260, dur=380, reveals=(row, col)))

    def fly(self, flight):
        self.flights.append(flight)
        if flight.reveals:
            self.scene.hidden.add(flight.reveals)

    def request(self, move):
        """A human's move: ask which tokens to return first if it would go over ten."""
        p = self.state.players[self.state.active_idx]
        gain = self.expected_gain(*move, self.state.bank)
        if gain and sum(p.tokens.values()) + sum(gain.values()) > 10 and move in check_all_available_moves(self.state):
            tokens = {g: p.tokens.get(g, 0) + gain.get(g, 0) for g in GEM_ORDER_WITH_GOLD}
            self.discard = {"move": move, "tokens": tokens, "back": dict.fromkeys(GEM_ORDER_WITH_GOLD, 0)}
        else:
            self.play(move)

    def undo(self):
        if not self.undo_stack:
            return self.say("Nothing to undo.", MUTED)
        self.state, self.scene.log, self.scene.last, self.turn = self.undo_stack.pop()
        self.flights.clear()
        self.scene.hidden.clear()
        self.clear()
        self.look = False
        self.say("Went back to your last turn.")

    # --- pausing ---
    def pause(self):
        if self.paused_at is None:
            self.paused_at = pygame.time.get_ticks()

    def resume(self):
        """Carry on, shifting every timer by the time spent paused."""
        if self.paused_at is None:
            return
        away = pygame.time.get_ticks() - self.paused_at
        self.paused_at = None
        self.bot_at += away
        self.note_until += away
        for f in self.flights:
            f.t0 += away

    # --- input ---
    def pick_gem(self, gem):
        picks, bank = self.scene.picks, self.state.bank
        self.scene.selected = None
        if gem == "gold":
            return self.say("You get gold by reserving a card.", BAD)
        if bank.get(gem, 0) - picks.count(gem) <= 0:
            return self.say(f"There is no {gem} left in the bank.", BAD)
        if gem in picks:
            if len(picks) > 1:
                return self.say("Take 2 of one colour, or 3 different colours.", BAD)
            if bank[gem] < 4:
                return self.say(f"To take 2, the bank needs at least 4 {gem}.", BAD)
        elif len(picks) == 3 or len(picks) == 2 and picks[0] == picks[1]:
            return self.say("That is a full pick. Take them, or click one below to remove it.", BAD)
        picks.append(gem)
        self.note = ""

    def primary(self):
        """Enter: do the obvious thing."""
        if self.discard:
            if sum(self.discard["back"].values()) == sum(self.discard["tokens"].values()) - 10:
                self.play(self.discard["move"], self.discard["back"])
        elif self.gem_move():
            self.request(self.gem_move())
        elif self.scene.selected:
            self.buy()
        elif check_all_available_moves(self.state) == [("SKIP", None)]:
            self.play(("SKIP", None))

    def buy(self):
        if self.scene.selected:
            card = _target_card(self.state, self.scene.selected)
            if player_can_afford(self.state.players[self.state.active_idx], card):
                self.play(("BUY", self.scene.selected))
            else:
                self.say("You cannot afford that card yet.", BAD)

    def reserve(self):
        if self.scene.selected and self.scene.selected[0] != "R":
            if len(self.state.players[self.state.active_idx].reserved) >= 3:
                self.say("You already have 3 reserved cards.", BAD)
            else:
                self.request(("RESERVE", self.scene.selected))

    def click(self, kind, payload):
        if kind == "bank" and not self.discard:
            self.pick_gem(payload)
        elif kind == "card" and not self.discard:
            self.scene.picks = []
            self.scene.selected = None if self.scene.selected == payload else payload
        elif kind == "unpick":
            self.scene.picks.pop(payload)
        elif kind == "return":
            if sum(self.discard["back"].values()) < sum(self.discard["tokens"].values()) - 10:
                self.discard["back"][payload] += 1
        elif kind == "keep":
            self.discard["back"][payload] -= 1
        elif kind in ("primary", "buy", "reserve", "clear", "undo"):
            getattr(self, kind)()
        elif kind == "help":
            self.help = not self.help
        elif kind == "look":
            self.look = True
        elif kind == "pause":
            self.pause()
        elif kind == "resume":
            self.resume()
        elif kind == "fullscreen":
            self.win.toggle_fullscreen()
        elif kind in ("menu", "again", "quit"):
            return kind
        return None

    def type_command(self, e):
        if e.key == pygame.K_ESCAPE:
            self.command = None
        elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            text, self.command = self.command, None
            if text.strip():
                try:
                    move = parse_move(text)
                except ValueError as err:
                    self.say(str(err), BAD)
                else:
                    self.play(move)
        elif e.key == pygame.K_BACKSPACE:
            self.command = self.command[:-1]
        elif e.unicode and (e.unicode.isalnum() or e.unicode in "(), -"):
            self.command += e.unicode

    def key(self, e):
        if self.help:
            self.help = False
        elif self.paused_at is not None:
            if e.key in (pygame.K_ESCAPE, pygame.K_p):
                self.resume()
            elif e.key in (pygame.K_h, pygame.K_F1):
                self.help = True
        elif self.command is not None:
            self.type_command(e)
        elif e.key == pygame.K_p or e.key == pygame.K_ESCAPE and not (
                self.discard or self.scene.picks or self.scene.selected):
            self.pause()
        elif e.key in (pygame.K_h, pygame.K_F1):
            self.help = True
        elif e.key == pygame.K_u:
            self.undo()
        elif e.key == pygame.K_v:
            self.scene.show_value = not self.scene.show_value
        elif not self.human_turn:
            return
        elif e.key == pygame.K_ESCAPE:
            self.clear()
        elif e.key in CONFIRM_KEYS:
            self.primary()
        elif e.unicode == "/" and not self.discard:
            self.command = ""
        elif self.discard:
            return
        elif pygame.K_1 <= e.key <= pygame.K_5:
            self.pick_gem(GEM_ORDER[e.key - pygame.K_1])
        elif e.key == pygame.K_b:
            self.buy()
        elif e.key == pygame.K_r:
            self.reserve()

    def update(self):
        st, now = self.state, pygame.time.get_ticks()
        if (not st.game_over and not self.human_turn and not self.help and self.paused_at is None
                and not self.flights and now >= self.bot_at):
            self.play(*self.bots[st.active_idx].choose(st, self.turn))

    # --- drawing ---
    def tray_text(self, title, line, colour=MUTED, x=None, w=430):
        x = TRAY.x + 20 if x is None else x
        if self.note and pygame.time.get_ticks() < self.note_until:
            line, colour = self.note, self.note_colour
        self.v.text(title, x, TRAY.y + 32, 21, IVORY, bold=True, max_w=w)
        self.v.text(line, x, TRAY.y + 64, 16, colour, max_w=w)

    def draw_tray(self):
        v, st, sc = self.v, self.state, self.scene
        me = st.players[st.active_idx]
        v.box(TRAY, radius=14)
        right, y, h = TRAY.right - 14, TRAY.y + 20, 56
        v.button((right - 66, y, 66, h), "Help", "help", key="H", size=16)
        v.button((right - 140, y, 66, h), "Undo", "undo", enabled=bool(self.undo_stack), key="U", size=16)
        v.button((right - 214, y, 66, h), "Pause", "pause", key="P", size=16)
        right -= 230

        if self.command is not None:
            return self.tray_text("Type a move", "/" + self.command + "_    e.g. T(DSE)  B(2,1)  R(0,3), then Enter", IVORY, w=600)
        if st.game_over:
            self.note = ""
            return self.tray_text("Game over", self.result_line(), IVORY)
        name = self.names[st.active_idx]
        if not self.human_turn:
            return self.tray_text(f"{name} is thinking", "Final round" if st.endgame else "", w=600)

        if self.discard:
            over = sum(self.discard["tokens"].values()) - 10
            left = over - sum(self.discard["back"].values())
            v.text(f"Over 10 tokens: return {over}", TRAY.x + 20, TRAY.y + 32, 18, IVORY, bold=True, max_w=200)
            v.text(f"Click {left} more" if left else "Ready", TRAY.x + 20, TRAY.y + 64, 16, MUTED)
            x = TRAY.x + 262
            for g in GEM_ORDER_WITH_GOLD:
                n, b = self.discard["tokens"][g] - self.discard["back"][g], self.discard["back"][g]
                if n + b:
                    ui.draw_token(v, g, x, TRAY.y + 40, 44, n, dim=not n)
                    if n:
                        v.hit((x - 22, TRAY.y + 18, 44, 44), "return", g)
                    if b:
                        v.text(f"-{b}", x, TRAY.y + 77, 17, BAD, "center", bold=True)
                        v.hit((x - 22, TRAY.y + 64, 44, 28), "keep", g)
                    x += 47
            v.button((right - 72, y, 72, h), "Cancel", "clear", key="Esc", size=15)
            v.button((right - 156, y, 78, h), "Return", "primary", enabled=not left, primary=True, key="Enter", size=16)
            return None

        if sc.picks:
            for i, g in enumerate(sc.picks):
                cx = TRAY.x + 50 + i * 66
                ui.draw_token(v, g, cx, TRAY.centery, 58)
                v.hit((cx - 29, TRAY.centery - 29, 58, 58), "unpick", i)
            n, first = len(sc.picks), sc.picks[0]
            ready = self.gem_move() is not None
            if ready:
                hint = "Ready to take"
            elif n == 1:
                hint = "Add 2 other colours" + (f", or {first} again" if st.bank[first] >= 4 else "")
            else:
                hint = "Add 1 more colour"
            self.tray_text("Taking gems", hint, x=TRAY.x + 226, w=230)
            v.button((right - 80, y, 80, h), "Clear", "clear", key="Esc")
            v.button((right - 192, y, 104, h), "Take", "primary", enabled=ready, primary=True, key="Enter")
            return None

        if sc.selected:
            card = _target_card(st, sc.selected)
            pay, missing = payment(me, card)
            can = player_can_afford(me, card)
            title = _card_name(card)
            if can:
                line, colour = ("Pay " + _join(f"{n} {g}" for g, n in pay.items()) if pay else "Free with your cards"), GOOD
            else:
                gaps = {g: n - me.bonuses.get(g, 0) - me.tokens.get(g, 0) for g, n in card_cost_lc(card).items()}
                line = "Short of " + _join(f"{n} {g}" for g, n in gaps.items() if n > 0)
                if me.tokens.get("gold", 0):
                    line += f" (your gold covers {me.tokens['gold']})"
                colour = BAD
            self.tray_text(title[0].upper() + title[1:], line, colour, w=350)
            x = right
            if sc.selected[0] != "R":
                full = len(me.reserved) >= 3
                v.button((x - 118, y, 118, h), "Reserve full" if full else "Reserve", "reserve", enabled=not full,
                         key="" if full else "R", size=16 if full else 18)
                x -= 126
            v.button((x - 118, y, 118, h), "Buy", "buy", enabled=can, primary=True, key="B")
            return None

        if check_all_available_moves(st) == [("SKIP", None)]:
            self.tray_text(f"{name}: no legal moves", "You have to pass this turn.")
            v.button((right - 118, y, 118, h), "Pass", "primary", primary=True, key="Enter")
            return None
        title = "Your turn" if name == "You" else f"{name}'s turn"
        self.tray_text(title + (" (final round)" if st.endgame else ""),
                       "Click gems to take them, or a card to buy or reserve it. Glowing cards are affordable.", w=630)
        return None

    def result_line(self):
        winners = [self.names[i] for i, _, _ in compute_winner(self.state)[0]]
        if len(winners) > 1:
            return f"{_join(winners)} tie"
        return "You win" if winners == ["You"] else f"{winners[0]} wins"

    def draw_result(self):
        v, st = self.v, self.state
        v.hits.clear()
        v.dim()
        n = len(st.players)
        r = pygame.Rect(LW / 2 - 290, LH / 2 - 150 - n * 27, 580, 260 + n * 54)
        v.box(r, (12, 40, 34, 255), (*BRASS, 255), 18, 2)
        v.text(self.result_line(), r.centerx, r.y + 58, 46, BRASS, "center", "display", True, max_w=520)
        order = sorted(range(n), key=lambda i: (-st.players[i].points, purchased_card_count(st.players[i])))
        y = r.y + 124
        for i in order:
            p = st.players[i]
            v.text(self.names[i], r.x + 50, y, 21, IVORY, bold=i == order[0])
            v.text(f"{purchased_card_count(p)} cards", r.x + 390, y, 16, MUTED, "right")
            v.text(f"{p.points} pts", r.right - 50, y, 23, BRASS, "right", bold=True)
            y += 54
        v.text("Ties go to the player with fewer cards.", r.centerx, y - 4, 14, MUTED, "center")
        y = r.bottom - 78
        v.button((r.x + 40, y, 158, 50), "Play again", "again", primary=True)
        v.button((r.x + 210, y, 126, 50), "View board", "look", size=17)
        v.button((r.x + 348, y, 94, 50), "Menu", "menu", size=17)
        v.button((r.x + 454, y, 86, 50), "Quit", "quit", size=17)

    def draw_pause(self):
        v = self.v
        v.hits.clear()
        v.dim()
        r = pygame.Rect(LW / 2 - 190, LH / 2 - 270, 380, 540)
        v.box(r, (12, 40, 34, 255), (*BRASS, 255), 18, 2)
        v.text("Paused", r.centerx, r.y + 58, 44, BRASS, "center", "display", True)
        y = r.y + 112
        screen = "Leave full screen" if self.win.fullscreen else "Full screen"
        for label, kind in (("Resume", "resume"), ("How to play", "help"), (screen, "fullscreen"),
                            ("Restart game", "again"), ("Main menu", "menu"), ("Quit to desktop", "quit")):
            v.button((r.x + 50, y, 280, 54), label, kind, primary=kind == "resume", size=19)
            y += 66
        v.text("Leaving or restarting loses this game.", r.centerx, r.bottom - 24, 14, MUTED, "center")

    def draw(self):
        v = self.v
        now = pygame.time.get_ticks() if self.paused_at is None else self.paused_at
        self.scene.interactive = self.paused_at is None and self.human_turn and not self.discard and self.command is None and not self.help
        ui.draw_board(v, self.state, self.scene)
        self.draw_tray()
        for f in [f for f in self.flights if f.step(now)]:
            self.flights.remove(f)
            self.scene.hidden.discard(f.reveals)
        ui.draw_overlays(v)
        if self.help:
            draw_help(v)
        elif self.paused_at is not None:
            self.draw_pause()
        elif self.state.game_over and not self.look and not self.flights:
            self.draw_result()

    def run(self):
        """Returns 'menu', 'again' or 'quit'."""
        while True:
            for e in self.win.events():
                if e.type == pygame.QUIT:
                    return "quit"
                if e.type == pygame.KEYDOWN:
                    self.key(e)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    kind, payload = self.v.pick()
                    if self.help:
                        self.help = False
                    elif kind:
                        leave = self.click(kind, payload)
                        if leave:
                            return leave
                        self.draw()     # refresh the clickable areas before the next event
            self.update()
            self.draw()
            self.win.flip()


# ------------------------ Help ------------------------

HELP = [
    ("Goal", "Be ahead when someone reaches 15 points. The round is finished before the game ends."),
    ("Take gems", "3 different colours, or 2 of one colour if the bank has 4 or more. You can hold 10 tokens."),
    ("Buy a card", "Pay its cost from the lower left. The gem at its top right is then a permanent discount."),
    ("Reserve", "Set a card aside for later and receive 1 gold, which stands in for any colour. Limit of 3."),
    ("Nobles", "Own enough cards in the colours shown and a noble visits you, worth 3 points."),
]
KEYS = [("1 to 5", "pick gems, top to bottom"), ("Enter", "confirm"), ("Esc", "cancel, or pause"), ("B / R", "buy / reserve"),
        ("U", "undo"), ("V", "show gem cost per point"), ("/", "type a move"), ("F11", "full screen")]


def draw_help(v):
    v.hits.clear()
    v.dim()
    r = pygame.Rect(LW / 2 - 440, 120, 880, 640)
    v.box(r, (12, 40, 34, 255), (*BRASS, 255), 18, 2)
    v.text("How to play", r.x + 44, r.y + 52, 36, BRASS, kind="display", bold=True)
    y = r.y + 112
    for head, body in HELP:
        v.text(head, r.x + 44, y, 18, IVORY, bold=True)
        v.text(body, r.x + 170, y, 17, MUTED, max_w=670)
        y += 44
    y += 14
    v.text("Keys", r.x + 44, y, 22, BRASS, kind="display", bold=True)
    for i, (k, what) in enumerate(KEYS):
        x, yy = r.x + 44 + (i % 2) * 400, y + 42 + (i // 2) * 36
        v.text(k, x, yy, 17, IVORY, bold=True)
        v.text(what, x + 90, yy, 17, MUTED)
    v.text("Click or press any key to close", r.centerx, r.bottom - 30, 15, MUTED, "center")


# ------------------------ Menu ------------------------

class Menu:
    def __init__(self, win):
        self.win, self.v = win, win.view
        self.count, self.speed = 2, "Normal"
        self.seats = ["human", "easy", "medium", "hard"]
        self.help = False
        self.error = ""
        self.fan = {}

    def chosen(self):
        return self.seats[:self.count]

    def segment(self, x, y, options, current, kind, w=128, h=46):
        """options: (value, label, enabled)."""
        for value, label, enabled in options:
            self.v.button((x, y, w, h), label, kind, value, enabled, primary=value == current, size=17)
            x += w + 8

    def fan_card(self, w, h, tier, gem, pts, i):
        key = (w, h, i)
        if key not in self.fan:
            face = A.card_face(w, h, tier, gem, pts, (), i + 3)
            pad = pygame.Surface((w + 4, h + 4), pygame.SRCALPHA)   # room for the rotated edge to blend
            pad.fill((*IVORY, 0))
            pad.blit(face, (2, 2))
            self.fan[key] = pygame.transform.rotozoom(pad, 24 - 12 * i, 1)
        return self.fan[key]

    def draw(self, loading=False):
        v = self.v
        v.hits.clear()
        v.screen.blit(A.felt(*v.screen.get_size()), (0, 0))
        fan = [(3, "emerald", 4), (2, "sapphire", 2), (3, "ruby", 5), (1, "diamond", 1), (3, "onyx", 3)]
        for i, (tier, gem, pts) in enumerate(fan):
            v.blit_c(self.fan_card(v.px(180), v.px(252), tier, gem, pts, i), 156 + i * 80, 470 + abs(i - 2) ** 2 * 11)
        for i, g in enumerate(A.TOKENS):
            ui.draw_token(v, g, 116 + i * 80, 739, 68)
        v.text("Splendor", 640, 128, 88, BRASS, kind="display", bold=True)

        x, y = 646, 226
        v.text("Players", x, y + 23, 19, IVORY, bold=True)
        self.segment(x + 130, y, [(n, str(n), True) for n in (2, 3, 4)], self.count, "count", 74)
        y += 84
        for i, kind in enumerate(self.chosen()):
            v.text(f"Seat {i + 1}", x, y + 23, 19, IVORY, bold=True)
            self.segment(x + 130, y, [((i, k), SEAT_LABEL[k], True) for k in SEAT_LABEL], (i, kind), "seat")
            y += 60
        v.text("The AI players taught themselves by playing each other.", x + 130, y + 10, 15, MUTED)
        y = 612
        v.text("AI speed", x, y + 23, 19, IVORY, bold=True)
        self.segment(x + 130, y, [(s, s, True) for s in BOT_DELAY], self.speed, "speed", 100)
        v.button((x, 706, 300, 66), "Loading..." if loading else "Start game", "start", primary=True, size=25)
        v.button((x + 316, 706, 170, 66), "How to play", "help", size=19)
        v.button((x + 502, 706, 120, 66), "Quit", "quit", size=19)
        if self.error:
            v.text(self.error, x, 800, 16, BAD, max_w=880)
        if self.help:
            draw_help(v)

    def run(self):
        """Returns (seats, speed), or None to quit."""
        while True:
            for e in self.win.events():
                if e.type == pygame.QUIT:
                    return None
                clicked = e.type == pygame.MOUSEBUTTONDOWN and e.button == 1
                if self.help and (clicked or e.type == pygame.KEYDOWN):
                    self.help = False
                    continue
                kind, value = self.v.pick() if clicked else (None, None)
                if e.type == pygame.KEYDOWN:
                    if e.key in CONFIRM_KEYS:
                        kind = "start"
                    elif e.key in (pygame.K_h, pygame.K_F1):
                        kind = "help"
                if kind == "quit":
                    return None
                if kind == "count":
                    self.count = value
                elif kind == "seat":
                    self.seats[value[0]] = value[1]
                elif kind == "speed":
                    self.speed = value
                elif kind == "help":
                    self.help = True
                elif kind == "start":
                    self.error = ""
                    self.draw(loading=True)
                    pygame.display.flip()
                    return self.chosen(), self.speed
            self.draw()
            self.win.flip()


def run_app():
    """Menu, then games, until the window is closed."""
    win = Window()
    menu = Menu(win)
    outcome = "menu"
    while True:
        if outcome == "menu":
            choice = menu.run()
            if choice is None:
                break
        seats, speed = choice
        try:
            game = Game(win, load_initial_state(len(seats)), list(seats), speed)
        except Exception as e:      # a missing or damaged model should not close the window
            menu.error, outcome = f"Could not start: {e}", "menu"
            continue
        outcome = game.run()
        if outcome == "quit":
            break
    pygame.quit()


def run_ui(state: GameState):
    """Play an existing state with a human in every seat."""
    win = Window()
    Game(win, state, ["human"] * len(state.players)).run()
    pygame.quit()


# ------------------------ Replay viewer ------------------------

def run_replay_ui(replay_path: str):
    """Step through a .replay file written by legacy_dqn/inspect_games.py (a pickle: only open files you trust)."""
    with open(replay_path, "rb") as f:
        data = pickle.load(f)
    states = [data["initial_state"]] + data["state_snapshots"]
    moves = data["moves"]
    win = Window()
    v, last = win.view, len(states) - 1
    names = [p.name for p in states[0].players]
    lines = [(s.active_idx, describe(s, parse_move(m))) for s, m in zip(states, moves)]
    step, playing, next_at = 0, False, 0

    while True:
        jump = None
        for e in win.events():
            if e.type == pygame.QUIT:
                return pygame.quit()
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    return pygame.quit()
                jump = {pygame.K_LEFT: "prev", pygame.K_RIGHT: "next", pygame.K_r: "first", pygame.K_HOME: "first",
                        pygame.K_END: "last", pygame.K_SPACE: "play"}.get(e.key)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                jump = v.pick()[0]
            if jump == "play":
                playing = not playing
            elif jump:
                playing = False
                step = {"prev": max(0, step - 1), "next": min(last, step + 1), "first": 0, "last": last}[jump]
        now = pygame.time.get_ticks()
        if playing and now >= next_at:
            step, next_at = min(last, step + 1), now + 700
            playing = step < last

        scene = Scene(names, last=dict((w, s[0].upper() + s[1:]) for w, s in lines[:step]), log=lines[:step])
        ui.draw_board(v, states[step], scene)
        v.box(TRAY, radius=14)
        v.text(f"Replay: move {step} of {last}", TRAY.x + 20, TRAY.y + 32, 21, IVORY, bold=True)
        if step:
            who, line = lines[step - 1]
            v.text(states[step].final_summary or f"{names[who]} {line}", TRAY.x + 20, TRAY.y + 64, 16, MUTED, max_w=410)
        x = TRAY.right - 14 - 5 * 86
        for label, kind, key in (("First", "first", "R"), ("Back", "prev", "Left"), ("Pause" if playing else "Play", "play", "Space"),
                                 ("Next", "next", "Right"), ("Last", "last", "End")):
            v.button((x + 6, TRAY.y + 20, 80, 56), label, kind, primary=kind == "play", key=key, size=16)
            x += 86
        ui.draw_overlays(v)
        win.flip()
