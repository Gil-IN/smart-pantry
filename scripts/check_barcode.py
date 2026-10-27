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
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            t0 = time.perf_counter()
            hits = reader.read(frame, thorough=args.thorough)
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
          "no barcode decoded — check the snapshot: sharpness < 100 usually means out of focus "
          "(move the product further away) or motion blur.")


if __name__ == "__main__":
    main()
