"""Test helpers: temp config and a tiny EAN-13 renderer (no external libs)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np

L = ["0001101", "0011001", "0010011", "0111101", "0100011",
     "0110001", "0101111", "0111011", "0110111", "0001011"]
R = ["".join("1" if b == "0" else "0" for b in c) for c in L]
G = [c[::-1] for c in R]
PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG",
          "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def ean13_bits(code: str) -> str:
    assert len(code) == 13 and code.isdigit()
    first, left, right = int(code[0]), code[1:7], code[7:]
    bits = "101"
    for d, p in zip(left, PARITY[first]):
        bits += (L if p == "L" else G)[int(d)]
    bits += "01010"
    for d in right:
        bits += R[int(d)]
    return bits + "101"


def render_ean13(code: str, module: int = 4, height: int | None = None, canvas=(720, 1280)) -> np.ndarray:
    """Black-on-white EAN-13 centred on a grey 'counter' frame (BGR).

    Real EAN-13 symbols are ~0.7x as tall as they are wide; keep that ratio.
    """
    bits = ean13_bits(code)
    height = height or int(0.7 * len(bits) * module)
    quiet = 12 * module
    w = len(bits) * module + 2 * quiet
    strip = np.full((height + 2 * quiet, w), 255, np.uint8)
    for i, b in enumerate(bits):
        if b == "1":
            strip[quiet:quiet + height, quiet + i * module: quiet + (i + 1) * module] = 0
    frame = np.full((*canvas, 3), 110, np.uint8)
    y0 = (canvas[0] - strip.shape[0]) // 2
    x0 = (canvas[1] - strip.shape[1]) // 2
    frame[y0:y0 + strip.shape[0], x0:x0 + strip.shape[1]] = strip[..., None]
    return frame


def temp_config(**overrides):
    """A Config pointing at a fresh temporary data dir."""
    tmp = tempfile.mkdtemp(prefix="pantry-test-")
    os.environ["PANTRY_DATA_DIR"] = tmp
    os.environ.setdefault("AUDIO_ENABLED", "0")
    from pantry.config import Config

    cfg = Config()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.ensure_dirs()
    return cfg, Path(tmp)
