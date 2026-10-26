"""End-to-end: synthetic camera → motion gate → state machine → barcode → DB → beep."""
import threading
import time
import unittest

import numpy as np

from pantry import db
from pantry.scanner import Scanner

from .helpers import render_ean13, temp_config
from .test_services import FakeOFF


def counter(seed):
    rng = np.random.default_rng(seed)
    base = np.full((720, 1280, 3), 110, np.int16) + rng.integers(-3, 4, (720, 1280, 3))
    return np.clip(base, 0, 255).astype(np.uint8)


class FakeCamera:
    """Plays a scripted list of (seconds, frame) segments in real time, then stops the scanner."""

    def __init__(self, script, scanner):
        self.script, self.scanner = script, scanner
        self.seq, self.t0 = 0, time.monotonic()
        total = sum(s for s, _ in script)
        threading.Timer(total, lambda: setattr(scanner, "running", False)).start()

    def read(self):
        elapsed, acc = time.monotonic() - self.t0, 0.0
        frame = self.script[-1][1]
        for secs, f in self.script:
            acc += secs
            if elapsed < acc:
                frame = f
                break
        self.seq += 1
        time.sleep(1 / 30)
        return self.seq, frame

    def stop(self):
        pass


class Beeps:
    def __init__(self):
        self.played = []

    def play(self, name):
        self.played.append(name)


class ScannerEndToEnd(unittest.TestCase):
    def test_barcode_held_then_removed_registers_once(self):
        cfg, _ = temp_config()
        scanner = Scanner(cfg, use_yolo=False)
        scanner.registry.off = FakeOFF(None)
        scanner.speaker = Beeps()
        empty = counter(0)
        code = render_ean13("7290000066318", module=3)
        script = [(0.6, empty), (1.8, code), (1.2, empty), (1.5, code), (0.8, empty)]
        scanner.run(camera=FakeCamera(script, scanner))

        conn = db.open_db(cfg.db_path)
        items = db.list_items(conn)
        self.assertEqual([i["barcode"] for i in items], ["7290000066318"] * 2)  # shown twice → two items
        self.assertEqual(scanner.speaker.played.count("success"), 2)
        self.assertNotIn("error", scanner.speaker.played)
        status, _ = db.kv_get(conn, "scanner")
        self.assertEqual(status["state"], "stopped")
        conn.close()


if __name__ == "__main__":
    unittest.main()
