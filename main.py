"""
python main.py                  play
python main.py game.replay      step through a recorded game
"""
import sys

from splendor.app import run_replay_ui, run_ui
from splendor.loader import load_initial_state

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_replay_ui(sys.argv[1])
    else:
        run_ui(load_initial_state(4))
