"""
python main.py                  play
python main.py game.replay      step through a recorded game
"""
import sys

from splendor.app import run_app, run_replay_ui

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_replay_ui(sys.argv[1])
    else:
        run_app()
