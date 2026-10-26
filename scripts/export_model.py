"""Export YOLOv8n to a faster runtime for the Pi.

    python scripts/export_model.py                 # NCNN (usually fastest on Pi CPUs)
    python scripts/export_model.py --format onnx
    python scripts/export_model.py --weights runs/detect/train/weights/best.pt   # your fine-tuned model

Then set YOLO_MODEL in .env to the printed path and compare with
scripts/benchmark.py --models yolov8n.pt <exported>.
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--format", default="ncnn", choices=["ncnn", "onnx", "openvino", "tflite"])
    ap.add_argument("--imgsz", type=int, default=320)
    args = ap.parse_args()

    from ultralytics import YOLO

    path = YOLO(args.weights).export(format=args.format, imgsz=args.imgsz)
    print(f"\nExported to: {path}\nAdd this to .env:\n  YOLO_MODEL={path}\n  YOLO_IMGSZ={args.imgsz}")


if __name__ == "__main__":
    main()
