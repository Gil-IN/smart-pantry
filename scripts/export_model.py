"""Export YOLOv8n to ONNX for the Pi.  Run on a laptop or in Google Colab, NOT on a Pi 3.

    pip install -r requirements-export.txt
    python scripts/export_model.py                         # → models/yolov8n.onnx (320×320)
    python scripts/export_model.py --weights runs/detect/train/weights/best.pt   # your fine-tuned model

Then copy it to the Pi:
    scp models/yolov8n.onnx pi@<pi-ip>:~/smart-pantry/models/
    ssh pi@<pi-ip> sudo systemctl restart pantry-scanner

Why ONNX: the Pi runs it with ONNX Runtime (~15 MB) instead of PyTorch (hundreds of MB),
which is the difference between fitting in a Pi 3's 1 GB of RAM or not. Opset 12 and
graph simplification keep the file loadable by OpenCV DNN too (the 32-bit OS fallback).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt", help="downloaded automatically if it's the stock name")
    ap.add_argument("--imgsz", type=int, default=320, help="320 is the sweet spot for a Pi 3")
    ap.add_argument("--format", default="onnx", choices=["onnx", "ncnn"])
    ap.add_argument("--out", default=str(ROOT / "models" / "yolov8n.onnx"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    if args.format == "ncnn":  # Pi 4/5 with ultralytics installed
        print(model.export(format="ncnn", imgsz=args.imgsz))
        return

    path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, out)
    names = [model.names[k] for k in sorted(model.names)]
    out.with_suffix(".names.json").write_text(json.dumps(names))  # for the OpenCV-DNN fallback
    size = out.stat().st_size / 1e6
    print(f"\nExported {out} ({size:.1f} MB, {args.imgsz}×{args.imgsz}, {len(names)} classes)")
    print(f"Copy both files to the Pi:\n  scp {out} {out.with_suffix('.names.json')} pi@<pi-ip>:~/smart-pantry/models/")


if __name__ == "__main__":
    main()
