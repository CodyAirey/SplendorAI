"""
Package the game as dist/Splendor.exe.

    pip install pygame numpy pyinstaller
    python build_exe.py

Build from an environment without PyTorch or numba: the game does not need them.
"""
import io
import os
import struct
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import PyInstaller.__main__

from splendor import assets
from splendor.paths import ROOT


def write_icon(path):
    """The ruby from the game, as a Windows .ico holding PNG images."""
    pygame.display.set_mode((1, 1))
    images = []
    for size in (16, 32, 48, 256):
        buf = io.BytesIO()
        pygame.image.save(assets.gem("ruby", size), buf, "icon.png")
        images.append((size, buf.getvalue()))
    offset = 6 + 16 * len(images)
    with open(path, "wb") as f:
        f.write(struct.pack("<HHH", 0, 1, len(images)))
        for size, data in images:
            f.write(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(data), offset))
            offset += len(data)
        for _, data in images:
            f.write(data)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        icon = os.path.join(tmp, "splendor.ico")
        write_icon(icon)
        pygame.quit()
        os.environ.pop("SDL_VIDEODRIVER")
        PyInstaller.__main__.run([
            os.path.join(ROOT, "main.py"), "--name", "Splendor", "--onefile", "--windowed", "--noconfirm", "--clean",
            "--icon", icon,
            "--add-data", os.path.join(ROOT, "data") + os.pathsep + "data",
            "--add-data", os.path.join(ROOT, "models") + os.pathsep + "models",
            "--exclude-module", "torch", "--exclude-module", "numba", "--exclude-module", "matplotlib",
            "--distpath", os.path.join(ROOT, "dist"), "--workpath", tmp, "--specpath", tmp,
        ])
