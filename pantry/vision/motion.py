"""Cheap motion and presence measurement (the "wake-on-motion" gate).

Two signals are computed on a small, blurred grayscale copy of each frame:

* motion_ratio   — fraction of pixels that changed since the *previous frame*.
                   High while a hand is moving; drops to ~0 when the item is held still.
* presence_ratio — fraction of pixels that differ from a learned *background*
                   (the empty counter). High while anything is in front of the camera.

Separating the two is what lets the state machine tell "something is moving"
from "something is sitting there, now is a good time to scan" from
"the counter is empty again". Each step costs a few milliseconds on a Pi.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionReading:
    motion_ratio: float
    presence_ratio: float
    # Bounding box of the "present" region in FULL-resolution coords (x, y, w, h).
    presence_bbox: tuple[int, int, int, int] | None
    mask: np.ndarray | None = None  # presence mask (small), for debug view


class MotionDetector:
    def __init__(self, width: int = 320, pixel_threshold: int = 25, blur: int = 21):
        self.width = width
        self.pixel_threshold = pixel_threshold
        self.blur = blur | 1  # kernel must be odd
        self._prev: np.ndarray | None = None
        self._background: np.ndarray | None = None  # float32
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # -- preprocessing -----------------------------------------------------
    def _prep(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = self.width / float(w)
        small = cv2.resize(frame, (self.width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        return cv2.GaussianBlur(gray, (self.blur, self.blur), 0)

    def _ratio(self, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
        diff = cv2.absdiff(a, b)
        _, mask = cv2.threshold(diff, self.pixel_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return float(np.count_nonzero(mask)) / mask.size, mask

    # -- public API ----------------------------------------------------------
    @property
    def has_background(self) -> bool:
        return self._background is not None

    def process(self, frame: np.ndarray) -> MotionReading:
        gray = self._prep(frame)
        if self._prev is None:
            self._prev = gray
        if self._background is None:
            self._background = gray.astype(np.float32)

        motion, _ = self._ratio(gray, self._prev)
        bg = cv2.convertScaleAbs(self._background)
        presence, mask = self._ratio(gray, bg)
        self._prev = gray
        self._last_gray = gray

        bbox = None
        if presence > 0:
            pts = cv2.findNonZero(mask)
            if pts is not None:
                x, y, w, h = cv2.boundingRect(pts)
                s = frame.shape[1] / float(self.width)
                bbox = (int(x * s), int(y * s), int(w * s), int(h * s))
        return MotionReading(motion, presence, bbox, mask)

    def learn_background(self, alpha: float) -> None:
        """Blend the latest frame into the background (call only when the counter is empty)."""
        if self._background is not None and getattr(self, "_last_gray", None) is not None:
            cv2.accumulateWeighted(self._last_gray, self._background, alpha)

    def reset_prev(self) -> None:
        """Forget the previous frame. Call after a slow step (inference): the next
        frame would otherwise be compared with one taken seconds earlier and any
        small drift would look like motion."""
        self._prev = None

    def reset_background(self) -> None:
        """Snap the background to the latest frame (lighting change / object left in view)."""
        if getattr(self, "_last_gray", None) is not None:
            self._background = self._last_gray.astype(np.float32)
