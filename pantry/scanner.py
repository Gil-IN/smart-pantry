"""The scanner service: camera → motion gate → identify → register → beep.

Run:  python -m pantry.scanner            (headless, as under systemd)
      python -m pantry.scanner --debug    (live overlay window + /dev/shm preview)
      python -m pantry.scanner --no-yolo  (barcodes only; starts in ~1 s)
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import time
from pathlib import Path

import cv2
import numpy as np

from . import db
from .audio import Speaker
from .config import ROOT, Config, load
from .services.registry import Registry
from .vision.barcode import BarcodeReader
from .vision.camera import Camera
from .vision.detector import ProduceDetector, group_by_label
from .vision.motion import MotionDetector, MotionReading
from .vision.state_machine import Action, ScannerStateMachine, State, Thresholds

log = logging.getLogger("pantry.scanner")
PREVIEW_PATH = Path("/dev/shm/pantry_live.jpg") if Path("/dev/shm").is_dir() else None
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")


def cpu_temp() -> float | None:
    """SoC temperature in °C. A Pi 3 starts throttling its clock at ~80 °C."""
    try:
        return round(int(THERMAL.read_text()) / 1000, 1)
    except (OSError, ValueError):
        return None

STATE_COLORS = {State.IDLE: (120, 120, 120), State.MOTION: (0, 200, 255),
                State.SCANNING: (255, 120, 0), State.COOLDOWN: (0, 200, 0)}


class Scanner:
    def __init__(self, cfg: Config, use_yolo: bool = True, debug: bool = False):
        self.cfg = cfg
        self.debug = debug
        self.motion = MotionDetector(cfg.motion_width, cfg.pixel_threshold)
        self.sm = ScannerStateMachine(Thresholds.from_config(cfg))
        self.barcodes = BarcodeReader()
        self.detector = (ProduceDetector(cfg.yolo_model, cfg.yolo_imgsz, cfg.yolo_conf, root=ROOT)
                         if use_yolo else None)
        self.registry = Registry(cfg)
        self.speaker = Speaker(cfg.sounds_dir, cfg.audio_device, cfg.audio_enabled)
        self.status_conn = db.open_db(cfg.db_path)
        self.running = True
        # temporal consensus for YOLO: the same label must win on consecutive frames
        self._vote_label: str | None = None
        self._vote_count = 0
        self.last_item: dict | None = None
        self.stats = {"scans": 0, "fps": 0.0, "loop_ms": 0.0}

    # ------------------------------------------------------------------ identify
    @staticmethod
    def roi(frame: np.ndarray, bbox, pad: float = 0.15) -> tuple[np.ndarray, int, int]:
        """Region of interest from the motion gate: decode/detect only where the object is.

        On a Pi 3 this is the difference between ~100 ms and ~30 ms per barcode
        attempt, and YOLO sees the item larger at the same input size.
        """
        H, W = frame.shape[:2]
        if not bbox:
            return frame, 0, 0
        x, y, w, h = bbox
        if w * h > 0.6 * W * H:  # object fills the view anyway
            return frame, 0, 0
        px, py = int(w * pad) + 16, int(h * pad) + 16
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(W, x + w + px), min(H, y + h + py)
        return frame[y0:y1, x0:x1], x0, y0

    def identify(self, frame: np.ndarray, reading: MotionReading) -> bool:
        roi, ox, oy = self.roi(frame, reading.presence_bbox)
        hits = []
        if self.cfg.camera_barcodes:
            t0 = time.perf_counter()
            hits = self.barcodes.read(roi)
            if not hits and roi is not frame:
                hits = self.barcodes.read(frame)  # bbox can clip a barcode at the edge of the item
            self.stats["barcode_ms"] = round((time.perf_counter() - t0) * 1000)
        if hits:
            for h in hits:
                item_id = self.registry.register_barcode(h.code, frame, reading.presence_bbox)
                self.last_item = {"id": item_id, "kind": "barcode", "code": h.code}
            self._vote_label, self._vote_count = None, 0
            return True

        if self.detector and self.detector.ready:
            dets = [d.shifted(ox, oy) for d in self.detector.detect(roi)]
            log.info("yolo %.0f ms on %dx%d: %s", self.detector.last_latency_ms, roi.shape[1], roi.shape[0],
                     ", ".join(f"{d.label} {d.confidence:.2f}" for d in dets[:3]) or "nothing")
            if not dets:
                self._vote_label, self._vote_count = None, 0
                return False
            top = dets[0].label
            self._vote_count = self._vote_count + 1 if top == self._vote_label else 1
            self._vote_label = top
            # Two-frame consensus guards against one-off false positives; a confident
            # single detection is accepted directly (on a Pi 3 a frame can take seconds).
            if self._vote_count >= 2 or dets[0].confidence >= self.cfg.yolo_single_conf:
                for label, group in group_by_label(dets).items():
                    item_id = self.registry.register_produce(label, group, frame)
                    self.last_item = {"id": item_id, "kind": "produce", "label": label}
                self._vote_label, self._vote_count = None, 0
                return True
        return False

    # ------------------------------------------------------------------ main loop
    def run(self, camera: Camera | None = None) -> None:
        if self.detector:
            try:
                self.detector.load()
            except Exception as exc:  # missing ultralytics/model must not kill barcode scanning
                log.error("YOLO unavailable (%s) — continuing with barcodes only", exc)
                self.detector = None
        cam = camera or Camera(self.cfg.camera_index, self.cfg.camera_width, self.cfg.camera_height,
                               self.cfg.camera_fps).start()
        log.info("scanner ready — barcode backends: %s, yolo: %s",
                 self.barcodes.backends, bool(self.detector))
        self.speaker.play("ready")

        last_seq, last_beat, last_retry, last_preview = -1, 0.0, time.monotonic(), 0.0
        frames, fps_t0 = 0, time.monotonic()
        try:
            while self.running:
                seq, frame = cam.read()
                if frame is None or seq == last_seq:
                    time.sleep(0.005)
                    continue
                last_seq = seq
                t0 = time.monotonic()

                reading = self.motion.process(frame)
                prev_state = self.sm.state
                action = self.sm.step(t0, reading.motion_ratio, reading.presence_ratio)
                if self.sm.state is State.SCANNING and prev_state is not State.SCANNING:
                    self._vote_label, self._vote_count = None, 0
                if self.sm.state is not prev_state:  # visible in journalctl: what the gate sees
                    log.info("state %s → %s  (motion %.3f, presence %.3f)", prev_state.value,
                             self.sm.state.value, reading.motion_ratio, reading.presence_ratio)
                self._handle(action, frame, reading, t0)

                frames += 1
                now = time.monotonic()
                self.stats["loop_ms"] = (now - t0) * 1000
                if now - fps_t0 >= 2:
                    self.stats["fps"] = round(frames / (now - fps_t0), 1)
                    frames, fps_t0 = 0, now
                if now - last_beat >= 2:
                    self._heartbeat()
                    last_beat = now
                if now - last_retry >= 300:
                    self.registry.retry_pending()
                    last_retry = now
                if self.debug and now - last_preview >= 0.5:
                    self._debug_view(frame, reading)
                    last_preview = now
                    # Only touch the GUI when a screen is attached; over SSH the
                    # live view goes to /dev/shm and the web app instead.
                    if os.environ.get("DISPLAY") and cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                # Idle duty-cycle: when nothing happens, run at idle_fps to keep the CPU cool.
                if self.sm.state is State.IDLE:
                    time.sleep(max(0.0, 1.0 / self.cfg.idle_fps - (time.monotonic() - t0)))
        finally:
            cam.stop()
            self.registry.close()
            db.kv_set(self.status_conn, "scanner", {"state": "stopped"})
            if self.debug:
                cv2.destroyAllWindows()

    def _handle(self, action: Action, frame, reading: MotionReading, t: float) -> None:
        if action is Action.LEARN_BACKGROUND:
            self.motion.learn_background(self.cfg.background_alpha)
        elif action is Action.RESET_BACKGROUND:
            log.info("background reset")
            self.motion.reset_background()
        elif action is Action.SCAN:
            try:
                found = self.identify(frame, reading)
                self.motion.reset_prev()  # identification is slow: don't diff against a stale frame
            except Exception:
                log.exception("identification failed")
                self.speaker.play("error")
                found = False
            if found:
                self.stats["scans"] += 1
                self.speaker.play("success")
                # cooldown starts when the beep sounds, not when the (slow) inference began
                self.sm.scan_succeeded(time.monotonic())
        elif action is Action.GIVE_UP:
            log.info("nothing identified within %.1fs", self.cfg.scan_timeout)
            if self.cfg.unknown_fallback and reading.presence_bbox:
                self.last_item = {"id": self.registry.register_unknown(frame, reading.presence_bbox),
                                  "kind": "unknown"}
                self.speaker.play("unknown")
            else:
                self.speaker.play("error")

    def _heartbeat(self) -> None:
        db.kv_set(self.status_conn, "scanner", {
            "state": self.sm.state.value,
            "fps": self.stats["fps"],
            "loop_ms": round(self.stats["loop_ms"], 1),
            "yolo_ms": round(self.detector.last_latency_ms, 1) if self.detector else None,
            "scans": self.stats["scans"],
            "barcode_backends": self.barcodes.backends,
            "yolo": bool(self.detector),
            "last_item": self.last_item,
            "yolo_backend": self.detector.backend if self.detector else None,
            "cpu_temp": cpu_temp(),
            "pid": os.getpid(),
        })

    def _debug_view(self, frame, reading: MotionReading) -> None:
        view = frame.copy()
        color = STATE_COLORS[self.sm.state]
        if reading.presence_bbox:
            x, y, w, h = reading.presence_bbox
            cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        lines = [f"{self.sm.state.value.upper()}",
                 f"motion {reading.motion_ratio:.3f}  presence {reading.presence_ratio:.3f}",
                 f"fps {self.stats['fps']}  loop {self.stats['loop_ms']:.0f} ms"]
        for i, text in enumerate(lines):
            cv2.putText(view, text, (12, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
            cv2.putText(view, text, (12, 30 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        if reading.mask is not None:  # picture-in-picture presence mask
            m = cv2.cvtColor(reading.mask, cv2.COLOR_GRAY2BGR)
            mh, mw = m.shape[:2]
            view[-mh - 10:-10, -mw - 10:-10] = m
        if PREVIEW_PATH:
            cv2.imwrite(str(PREVIEW_PATH), view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if os.environ.get("DISPLAY"):
            cv2.imshow("Smart Pantry scanner", view)


def main() -> None:
    ap = argparse.ArgumentParser(description="Smart Pantry scanner service")
    ap.add_argument("--debug", action="store_true", help="overlay window + live preview in the web app")
    ap.add_argument("--no-yolo", action="store_true", help="barcodes only")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    scanner = Scanner(load(), use_yolo=not args.no_yolo, debug=args.debug)

    def stop(*_):
        scanner.running = False
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    scanner.run()


if __name__ == "__main__":
    main()
