"""Hands-on barcode check — run on the Pi while the scanner service is stopped.

    sudo systemctl stop pantry-scanner
    .venv/bin/python scripts/check_barcode.py            # 15 s at 1280x720
    .venv/bin/python scripts/check_barcode.py --res 1920x1080
    sudo systemctl start pantry-scanner

Hold a product with its barcode facing the camera. Every second it prints whether a
barcode was decoded and how sharp the frame is, and saves the latest frame to
data/images/snapshot.jpg — open http://<pi-ip>:8000/images/snapshot.jpg to see exactly
what the camera sees (focus, distance, glare).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pantry.config import load  # noqa: E402
from pantry.vision.barcode import BarcodeReader  # noqa: E402
from pantry.vision.camera import Camera  # noqa: E402


def best_tile_sharpness(gray, tile: int = 96) -> float:
    """Focus score of the most detailed region (the barcode), not the whole frame —
    a plain wall in the background would otherwise drag the average to ~0."""
    small = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])))
    lap = cv2.Laplacian(small, cv2.CV_64F)
    best = 0.0
    for y in range(0, lap.shape[0] - tile + 1, tile // 2):
        for x in range(0, lap.shape[1] - tile + 1, tile // 2):
            best = max(best, float(lap[y:y + tile, x:x + tile].var()))
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--thorough", action="store_true", help="also try the slow OpenCV decoder")
    args = ap.parse_args()
    w, h = (int(v) for v in args.res.lower().split("x"))
    cfg = load()
    out = cfg.images_dir / "snapshot.jpg"
    reader = BarcodeReader()
    print(f"decoders: {reader.backends}")
    cam = Camera(cfg.camera_index, w, h, 10).start()
    print(f"camera delivers {cam.read()[1].shape[1]}x{cam.read()[1].shape[0]}  — hold a barcode up now")
    t_end = time.time() + args.seconds
    found = set()
    try:
        while time.time() < t_end:
            _, frame = cam.read()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = best_tile_sharpness(gray)
            t0 = time.perf_counter()
            hits = reader.read(frame, thorough=args.thorough)
            if not hits:  # like the scanner's ROI: centre crop gets upscale + rotation passes
                H, W = gray.shape
                hits = reader.read(frame[H // 4:3 * H // 4, W // 4:3 * W // 4])
            ms = (time.perf_counter() - t0) * 1000
            cv2.imwrite(str(out), frame)
            codes = [hit.code for hit in hits]
            found.update(codes)
            print(f"{'FOUND ' + ','.join(codes) if codes else 'no barcode':<28} "
                  f"sharpness {sharp:6.0f}  brightness {gray.mean():5.0f}  decode {ms:4.0f} ms")
            time.sleep(0.3)
    finally:
        cam.stop()
    print(f"\nsnapshot: {out}  (open http://<pi-ip>:8000/images/snapshot.jpg)")
    print("result:", ", ".join(sorted(found)) if found else
          "no barcode decoded — open the snapshot: can you count the individual bars? If they "
          "smear together the lens can't focus that close (move further away / more light); if "
          "the barcode is tiny, bring it closer or use --res 1920x1080.")


if __name__ == "__main__":
    main()
