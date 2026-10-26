"""Threaded USB-webcam capture that always serves the *latest* frame.

OpenCV's VideoCapture buffers frames. If processing is slower than the camera
(YOLO on a Pi is), a naive `cap.read()` loop returns frames that are seconds
old. A background thread that keeps draining the device solves that, and lets
the main loop sleep while idle without the buffer filling up.
"""
from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 15):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not cap.isOpened():  # non-Linux dev machines
            cap = cv2.VideoCapture(self.index)
        # MJPG lets most USB webcams deliver 720p at full frame rate over USB 2.0.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.index}")
        log.info("camera %s opened at %dx%d", self.index,
                 int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return cap

    def start(self) -> "Camera":
        self._cap = self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        # wait for the first frame
        deadline = time.time() + 5
        while self._frame is None and time.time() < deadline:
            time.sleep(0.05)
        if self._frame is None:
            raise RuntimeError("camera opened but produced no frames")
        return self

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                failures += 1
                if failures > 30:  # unplugged? try to reopen
                    log.warning("camera read failing, reopening")
                    self._cap.release()
                    time.sleep(1)
                    try:
                        self._cap = self._open()
                    except RuntimeError as exc:
                        log.error("%s", exc)
                    failures = 0
                time.sleep(0.03)
                continue
            failures = 0
            with self._lock:
                self._frame = frame
                self._seq += 1

    def read(self) -> tuple[int, np.ndarray | None]:
        """Return (sequence number, copy of latest frame)."""
        with self._lock:
            return self._seq, None if self._frame is None else self._frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()
