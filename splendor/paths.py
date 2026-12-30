"""Where the game's files live, both in the source folder and inside the packaged .exe."""
import os
import sys

ROOT = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
