# Splendor

The board game **Splendor** in Python: a full Pygame interface, and AI opponents that taught themselves to play.

![A four-player game](docs/screenshot.png)

- **Play** with 2–4 seats, each a person or an Easy, Medium or Hard AI.
- **Learned opponents** trained by self-play on a GPU. The [training report](docs/training/README.md) covers how, with graphs.
- **Artwork drawn in code**, so it is sharp at any window size and there are no image files.

## Play

Run `dist/Splendor.exe` if you have built it (see below), or from source:

```bash
pip install -r requirements.txt
python main.py
```

- **Take gems:** click tokens in the bank, then **Take**.
- **Buy or reserve:** click a card, then **Buy** or **Reserve**. Cards you can afford glow.
- **Over 10 tokens:** you choose which ones to return.

| Key | Action |
|-----|--------|
| `1`–`5` | Pick gems, top to bottom |
| `Enter` / `Esc` | Confirm / cancel |
| `B` / `R` | Buy / reserve the selected card |
| `P`, or `Esc` with nothing selected | Pause menu: resume, restart, main menu, quit |
| `U` | Undo to your last turn |
| `V` | Show gem cost per point on cards |
| `H` | Rules and keys |
| `/` | Type a move, e.g. `T(DSE)`, `R(0,3)`, `B(2,1)` |
| `F11` | Full screen |

## Build the .exe

```bash
pip install pygame numpy pyinstaller
python build_exe.py
```

Use an environment without PyTorch, or the file will be far larger than it needs to be.

## Train the AI

```bash
pip install -r requirements-train.txt      # install a CUDA build of PyTorch first to use a GPU
python -m rl.train --run mine --minutes 60 --games 2048 --hidden 1024 512 256 --batch 8192 --replay 800000
python -m rl.analyse mine                  # strength, habits and strategy of its snapshots
```

Runs are saved in `rl/runs/`. To play against a result, copy a snapshot over `models/easy.npz`, `medium.npz` or `hard.npz`.

## Layout

| Path | Contents |
|------|----------|
| `main.py` | Starts the game, or replays a `.replay` file |
| `splendor/` | The game: rules (`engine.py`), interface (`app.py`, `ui_components.py`, `assets.py`), AI players (`bots.py`) |
| `rl/` | Training: fast simulator (`core.py`), trainer (`train.py`), and the tests behind the report |
| `models/` | The three AI levels |
| `data/` | Cards, nobles and the move list |
| `docs/` | Training report and screenshot |
| `tests/` | `python -m unittest`, plus a rules fuzzer: `python -m tests.fuzz_engine` |
| `legacy_dqn/` | The project's first AI, a two-player DQN, with its checkpoints and replay recorder |

---

A personal project. Splendor is a trademark of its respective owners; this code is for learning and demonstration only.
