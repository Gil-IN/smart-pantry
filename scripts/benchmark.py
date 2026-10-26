"""Measure what each pipeline stage costs on *this* machine (run it on the Pi).

    python scripts/benchmark.py                      # motion gate + barcode + YOLO (ONNX)
    python scripts/benchmark.py --imgsz 256          # try a smaller input on a Pi 3
    python scripts/benchmark.py --no-yolo

Prints a Markdown table you can paste straight into the README. The point of
the numbers: the motion gate costs a few ms per frame, YOLO costs 10-100x more,
which is why YOLO only runs when something is held still in front of the camera.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pantry.vision.barcode import BarcodeReader  # noqa: E402
from pantry.vision.motion import MotionDetector  # noqa: E402


def cpu_temp() -> float | None:
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(p.read_text()) / 1000
    except (OSError, ValueError):
        return None


def board() -> str:
    p = Path("/proc/device-tree/model")
    try:
        return p.read_text().strip("\x00\n")
    except OSError:
        import platform
        return f"{platform.system()} {platform.machine()}"


def timeit(fn, frames, warmup=3):
    for f in frames[:warmup]:
        fn(f)
    out = []
    for f in frames:
        t = time.perf_counter()
        fn(f)
        out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out), max(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["models/yolov8n.onnx"])
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--no-yolo", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(args.frames)]
    rows = []
    t0 = cpu_temp()

    md = MotionDetector()
    rows.append(("Motion gate (320 px, blur, 2 diffs)", *timeit(md.process, frames)))
    reader = BarcodeReader()
    rows.append((f"Barcode decode ({'+'.join(reader.backends)}, no code in view)",
                 *timeit(reader.read, frames[:15], warmup=2)))

    if not args.no_yolo:
        from pantry.vision.detector import ProduceDetector
        for m in args.models:
            try:
                det = ProduceDetector(m, imgsz=args.imgsz, root=Path(__file__).resolve().parent.parent).load()
            except Exception as exc:
                print(f"skipping {m}: {exc}", file=sys.stderr)
                continue
            rows.append((f"YOLOv8n `{Path(m).name}` via {det.backend}", *timeit(det.detect, frames[:20])))

    t1 = cpu_temp()
    print(f"\n**{board()}**" + (f" — CPU {t0:.0f} °C → {t1:.0f} °C" if t0 and t1 else "") + "\n")
    print("| Stage | Median (ms) | Worst (ms) | Max FPS |")
    print("|---|---:|---:|---:|")
    for name, med, worst in rows:
        print(f"| {name} | {med:.1f} | {worst:.1f} | {1000 / med:.0f} |")


if __name__ == "__main__":
    main()
