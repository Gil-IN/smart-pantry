"""Audio feedback: you hear the result, so you never need to look at the phone.

Tones are synthesized once into WAV files (no binary assets in the repo) and
played with ALSA's `aplay` in a detached subprocess so the vision loop never
blocks on audio.

  success  — short rising two-note "ding-ding"  (item registered)
  unknown  — single mid tone                    (saved as unknown item, name it in the app)
  error    — low double buzz                    (something went wrong)
  ready    — soft three-note chime              (scanner started)
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
RATE = 22050

# name -> list of (frequency Hz, duration s); 0 Hz = silence
TONES: dict[str, list[tuple[float, float]]] = {
    "success": [(1046.5, 0.09), (0, 0.03), (1568.0, 0.14)],
    "unknown": [(784.0, 0.22)],
    "error": [(196.0, 0.15), (0, 0.06), (196.0, 0.22)],
    "ready": [(523.3, 0.1), (659.3, 0.1), (784.0, 0.18)],
}


def _synth(notes: list[tuple[float, float]], volume: float = 0.55) -> np.ndarray:
    chunks = []
    for freq, dur in notes:
        n = int(RATE * dur)
        t = np.arange(n) / RATE
        if freq <= 0:
            chunks.append(np.zeros(n))
            continue
        tone = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)  # a little "bell"
        env = np.minimum(1.0, np.minimum(t / 0.008, (dur - t) / 0.04))       # no clicks
        chunks.append(tone * np.clip(env, 0, 1))
    audio = np.concatenate(chunks)
    audio = audio / max(1e-9, np.abs(audio).max()) * volume
    return (audio * 32767).astype(np.int16)


def ensure_sounds(sounds_dir: Path) -> dict[str, Path]:
    sounds_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, notes in TONES.items():
        p = sounds_dir / f"{name}.wav"
        if not p.exists():
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(_synth(notes).tobytes())
        paths[name] = p
    return paths


class Speaker:
    def __init__(self, sounds_dir: Path, device: str = "default", enabled: bool = True):
        self.paths = ensure_sounds(sounds_dir)
        self.device = device
        self.player = shutil.which("aplay")
        self.enabled = enabled and self.player is not None
        if enabled and not self.player:
            log.warning("aplay not found (apt install alsa-utils) — audio disabled")

    def play(self, name: str) -> None:
        log.info("♪ %s", name)
        if not self.enabled or name not in self.paths:
            return
        self._procs = [p for p in getattr(self, "_procs", []) if p.poll() is None]  # reap
        try:
            self._procs.append(subprocess.Popen(
                [self.player, "-q", "-D", self.device, str(self.paths[name])],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ))
        except OSError as exc:
            log.warning("audio failed: %s", exc)
