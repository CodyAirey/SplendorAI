"""python -m unittest        (no window is opened)"""
import copy
import os
import random
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from rl import check
from splendor import app, move_parser, ui_components as ui
from splendor.bots import LEVELS, make_bot
from splendor.engine import GEM_ORDER_WITH_GOLD, apply_move, check_all_available_moves
from splendor.loader import load_initial_state


class Rules(unittest.TestCase):
    def test_unaffordable_reserved_card_is_kept(self):
        s = load_initial_state(2)
        p, card = s.players[s.active_idx], s.table_t3.pop(0)
        p.reserved.append(card)
        before = s.active_idx
        self.assertIn("Cannot", apply_move(s, ("BUY", ("R", 0))))
        self.assertEqual((p.reserved, s.active_idx), ([card], before))

    def test_player_chooses_what_to_return(self):
        s = load_initial_state(2)
        p = s.players[s.active_idx]
        p.tokens.update(diamond=4, ruby=4, onyx=1)
        apply_move(s, ("TAKE_3", ("D", "S", "E")), {"ruby": 2})
        self.assertEqual((p.tokens["ruby"], p.tokens["diamond"], sum(p.tokens.values())), (2, 5, 10))

    def test_passing_can_end_the_final_round(self):
        s = load_initial_state(3)
        s.endgame, s.endgame_last_player_idx = True, s.active_idx
        apply_move(s, ("SKIP", None))
        self.assertTrue(s.game_over)

    def test_only_nobles_in_play_are_loaded(self):
        self.assertEqual([len(load_initial_state(n).nobles) for n in (2, 3, 4)], [3, 4, 5])

    def test_parser(self):
        self.assertEqual(move_parser.parse_move("b(r,1)"), ("BUY", ("R", 1)))
        for bad in ("T(DDG)", "T(DR)", "B(3,0)", "R(0,4)", "X(DSR)"):
            self.assertRaises(ValueError, move_parser.parse_move, bad)

    def test_training_simulator_matches_engine(self):
        check.main(games=9, seed=1)


class Bots(unittest.TestCase):
    def test_every_level_plays_legal_games(self):
        for level in LEVELS:
            bot = make_bot(level)
            for n in (2, 4):
                s, turn = load_initial_state(n), 0
                while not s.game_over and turn < 400:
                    move, back = bot.choose(s, turn)
                    self.assertIn(move, check_all_available_moves(s))
                    apply_move(s, move, back)
                    turn += 1
                self.assertTrue(s.game_over)


class Window(unittest.TestCase):
    def setUp(self):
        random.seed(3)
        self.win = app.Window()

    def click(self, game, kind):
        rect = [r for r, k, _ in game.v.hits if k == kind][0]
        game.v.mouse = rect.center
        return game.click(*game.v.pick())

    def test_clicking_through_a_game(self):
        g = app.Game(self.win, load_initial_state(2), ["human", "easy"], "Fast")
        g.delay = g.bot_at = 0
        for _ in range(4000):
            for f in g.flights:
                f.t0 -= 5000
            g.update()
            g.draw()
            if g.state.game_over and not g.flights:
                break
            hits = [h for h in g.v.hits if h[1] in ("bank", "card", "primary", "buy", "reserve", "return", "clear")]
            if g.human_turn and hits:
                main = [h for h in hits if h[1] in ("primary", "buy", "return")]
                rect, _, _ = random.choice(main if main and random.random() < .8 else hits)
                g.v.mouse = rect.center
                g.click(*g.v.pick())
            for gem in GEM_ORDER_WITH_GOLD:
                total = g.state.bank[gem] + sum(p.tokens[gem] for p in g.state.players)
                self.assertEqual(total, 5 if gem == "gold" else 4)
        self.assertTrue(g.state.game_over)
        g.draw()
        self.assertEqual(self.click(g, "again"), "again")

    def test_pause_freezes_the_game_and_can_quit(self):
        g = app.Game(self.win, load_initial_state(2), ["easy", "easy"], "Fast")
        g.bot_at = 0
        g.key(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, unicode=""))
        g.update()
        g.draw()
        self.assertEqual(g.turn, 0)
        self.assertEqual([self.click(g, k) for k in ("quit", "menu", "again")], ["quit", "menu", "again"])
        self.click(g, "resume")
        g.bot_at = 0
        g.update()
        self.assertEqual(g.turn, 1)

    def test_undo(self):
        g = app.Game(self.win, load_initial_state(2), ["human", "human"])
        before = copy.deepcopy(g.state.bank)
        g.play(("TAKE_2", "D"))
        g.undo()
        self.assertEqual((g.state.bank, g.turn), (before, 0))


if __name__ == "__main__":
    unittest.main()
