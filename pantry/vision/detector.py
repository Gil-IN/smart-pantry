"""Produce detection with YOLOv8n.

Two backends, chosen by the model file:

* `*.onnx`  → **ONNX Runtime** (or OpenCV DNN if onnxruntime is missing).
              No PyTorch on the device. This is the default and the only
              realistic option on a Raspberry Pi 3 (1 GB RAM): PyTorch alone
              needs more memory than the whole board has to spare.
* anything else (`.pt`, `*_ncnn_model/`, ...) → Ultralytics, for Pi 4/5 or a laptop.

Export the ONNX file on a laptop or in Colab (scripts/export_model.py) and
copy it to `models/yolov8n.onnx` on the Pi.

The stock COCO model only knows a handful of produce classes (banana, apple,
orange, broccoli, carrot). A custom model fine-tuned on produce is detected
automatically and every class it knows is accepted.
"""
from __future__ import annotations

import ast
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# COCO classes that are actual groceries you'd put in a fridge.
COCO_PRODUCE = {"banana", "apple", "orange", "broccoli", "carrot"}
COCO_SIGNATURE = {"person", "bicycle", "car", "toothbrush"}  # to recognise the stock model

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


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

    def shifted(self, dx: int, dy: int) -> "Detection":
        x1, y1, x2, y2 = self.box
        return Detection(self.label, self.confidence, (x1 + dx, y1 + dy, x2 + dx, y2 + dy))


# --------------------------------------------------------------------------- pre/post-processing

def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size×size with grey (what YOLOv8 was trained on)."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = resized
    return out, r, (px, py)


def to_blob(img: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 → RGB float32 1x3xHxW in [0, 1]."""
    return np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def postprocess(output: np.ndarray, names: list[str], conf: float, ratio: float,
                pad: tuple[int, int], shape: tuple[int, int], iou: float = 0.5) -> list[Detection]:
    """Decode a raw YOLOv8 head: (1, 4 + n_classes, n_anchors), boxes as cx, cy, w, h."""
    pred = np.squeeze(output, 0)
    if pred.shape[0] < pred.shape[1]:  # (84, N) → (N, 84)
        pred = pred.T
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf
    if not keep.any():
        return []
    pred, cls, best = pred[keep], cls[keep], best[keep]
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = (cx - bw / 2 - pad[0]) / ratio
    y1 = (cy - bh / 2 - pad[1]) / ratio
    bw, bh = bw / ratio, bh / ratio
    H, W = shape
    boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, bw, bh)]
    # class-aware NMS: offset boxes per class so different classes never suppress each other
    offset = cls.astype(np.float32) * 4096.0
    nms_boxes = [[b[0] + o, b[1] + o, b[2], b[3]] for b, o in zip(boxes, offset)]
    idx = cv2.dnn.NMSBoxes(nms_boxes, best.tolist(), conf, iou)
    out = []
    for i in np.array(idx).flatten():
        bx, by, bw_, bh_ = boxes[i]
        x1_, y1_ = int(max(0, bx)), int(max(0, by))
        x2_, y2_ = int(min(W, bx + bw_)), int(min(H, by + bh_))
        if x2_ <= x1_ or y2_ <= y1_:
            continue
        label = names[cls[i]] if cls[i] < len(names) else str(cls[i])
        out.append(Detection(label.lower(), float(best[i]), (x1_, y1_, x2_, y2_)))
    return out


# --------------------------------------------------------------------------- backends

class _OnnxBackend:
    def __init__(self, path: str, imgsz: int):
        self.imgsz = imgsz
        self.names: list[str] = []
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = os.cpu_count() or 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            inp = self.sess.get_inputs()[0]
            self.input_name = inp.name
            if isinstance(inp.shape[-1], int):  # model exported with a fixed size wins
                self.imgsz = inp.shape[-1]
            meta = self.sess.get_modelmeta().custom_metadata_map
            if "names" in meta:  # Ultralytics stores "{0: 'person', ...}"
                d = ast.literal_eval(meta["names"])
                self.names = [d[k] for k in sorted(d)]
            self.kind = "onnxruntime"
        except ImportError:
            self.sess = None
            self.net = cv2.dnn.readNetFromONNX(path)
            self.kind = "opencv-dnn"
        if not self.names:
            sidecar = Path(path).with_suffix(".names.json")
            self.names = json.loads(sidecar.read_text()) if sidecar.exists() else COCO80

    def __call__(self, frame: np.ndarray, conf: float) -> list[Detection]:
        img, ratio, pad = letterbox(frame, self.imgsz)
        blob = to_blob(img)
        if self.sess is not None:
            out = self.sess.run(None, {self.input_name: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()
        return postprocess(out, self.names, conf, ratio, pad, frame.shape[:2])


class _UltralyticsBackend:
    kind = "ultralytics"

    def __init__(self, path: str, imgsz: int):
        from ultralytics import YOLO  # heavy import: only when actually used

        self.model = YOLO(path, task="detect")
        self.imgsz = imgsz
        self.names = [str(self.model.names[k]) for k in sorted(self.model.names)]

    def __call__(self, frame: np.ndarray, conf: float) -> list[Detection]:
        result = self.model.predict(frame, imgsz=self.imgsz, conf=conf, verbose=False)[0]
        out = []
        for box in result.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            out.append(Detection(str(result.names[int(box.cls)]).lower(), float(box.conf), (x1, y1, x2, y2)))
        return out


# --------------------------------------------------------------------------- public API

class ProduceDetector:
    def __init__(self, model_path: str, imgsz: int = 320, conf: float = 0.45, root: Path | None = None):
        p = Path(model_path)
        if not p.is_absolute() and root is not None and (root / p).exists():
            p = root / p
        self.model_path = str(p)
        self.imgsz = imgsz
        self.conf = conf
        self._backend = None
        self.allowed: set[str] | None = None
        self.last_latency_ms: float = 0.0

    @property
    def backend(self) -> str:
        return getattr(self._backend, "kind", "none")

    def load(self) -> "ProduceDetector":
        t0 = time.perf_counter()
        if self.model_path.lower().endswith(".onnx"):
            if not Path(self.model_path).exists():
                raise FileNotFoundError(
                    f"{self.model_path} not found — export it on a laptop/Colab with "
                    f"scripts/export_model.py and copy it to the Pi (see models/README.md)")
            self._backend = _OnnxBackend(self.model_path, self.imgsz)
        else:
            self._backend = _UltralyticsBackend(self.model_path, self.imgsz)
        names = {n.lower() for n in self._backend.names}
        self.allowed = COCO_PRODUCE if COCO_SIGNATURE <= names else None
        log.info("YOLO %s loaded via %s in %.1fs (%s)", self.model_path, self.backend,
                 time.perf_counter() - t0,
                 "stock COCO, produce subset" if self.allowed else f"custom, {len(names)} classes")
        # Warm-up: the first inference is always slow (allocation, graph setup).
        self.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        return self

    @property
    def ready(self) -> bool:
        return self._backend is not None

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._backend is None:
            return []
        t0 = time.perf_counter()
        dets = self._backend(frame, self.conf)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        if self.allowed is not None:
            dets = [d for d in dets if d.label in self.allowed]
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets


def group_by_label(dets: list[Detection]) -> dict[str, list[Detection]]:
    """Three apples in one frame → one 'apple' entry with quantity 3."""
    groups: dict[str, list[Detection]] = {}
    for d in dets:
        groups.setdefault(d.label, []).append(d)
    return groups
