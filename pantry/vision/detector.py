"""Produce detection with YOLOv8n (Ultralytics).

The stock COCO model only knows a handful of produce classes (banana, apple,
orange, broccoli, carrot). When `YOLO_MODEL` points to a custom model
fine-tuned on produce, every class it knows is accepted automatically.

`YOLO_MODEL` may be:
  * yolov8n.pt                 — PyTorch weights (simplest, slowest on a Pi)
  * yolov8n.onnx               — ONNX Runtime
  * yolov8n_ncnn_model/        — NCNN export (usually fastest on Raspberry Pi CPUs)
See scripts/export_model.py and scripts/benchmark.py.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

# COCO classes that are actual groceries you'd put in a fridge.
COCO_PRODUCE = {"banana", "apple", "orange", "broccoli", "carrot"}
COCO_SIGNATURE = {"person", "bicycle", "car", "toothbrush"}  # to recognise the stock model


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 (pixels)

    def crop(self, frame: np.ndarray, pad: float = 0.08) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.box
        px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
        return frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


class ProduceDetector:
    def __init__(self, model_path: str, imgsz: int = 320, conf: float = 0.45):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self._model = None
        self.allowed: set[str] | None = None
        self.last_latency_ms: float = 0.0

    def load(self) -> "ProduceDetector":
        from ultralytics import YOLO  # heavy import: only when the scanner starts

        t0 = time.perf_counter()
        self._model = YOLO(self.model_path, task="detect")
        names = {str(n).lower() for n in self._model.names.values()}
        self.allowed = COCO_PRODUCE if COCO_SIGNATURE <= names else None
        log.info("YOLO model %s loaded in %.1fs (%s)", self.model_path, time.perf_counter() - t0,
                 "stock COCO, produce subset" if self.allowed else f"custom, {len(names)} classes")
        # Warm-up: the first inference is always slow (allocation, graph setup).
        self.detect(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8))
        return self

    @property
    def ready(self) -> bool:
        return self._model is not None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._model is None:
            return []
        t0 = time.perf_counter()
        result = self._model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        out: list[Detection] = []
        names = result.names
        for box in result.boxes:
            label = str(names[int(box.cls)]).lower()
            if self.allowed is not None and label not in self.allowed:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(Detection(label, float(box.conf), (x1, y1, x2, y2)))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out


def group_by_label(dets: list[Detection]) -> dict[str, list[Detection]]:
    """Three apples in one frame → one 'apple' entry with quantity 3."""
    groups: dict[str, list[Detection]] = {}
    for d in dets:
        groups.setdefault(d.label, []).append(d)
    return groups
