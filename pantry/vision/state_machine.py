"""Scanner state machine — pure logic, no camera, no I/O.

    IDLE ──motion / presence──▶ MOTION ──still for settle_s──▶ SCANNING
      ▲                           │  (nothing left in view)        │ found / gave up
      │◀──────────────────────────┘                                ▼
      └────────── counter empty for clear_s ─────────────────── COOLDOWN

Why this shape:
* Expensive inference (barcode decode, YOLO) only runs in SCANNING, i.e. on a
  sharp frame of an object held still — never on motion-blurred hand frames.
* COOLDOWN waits until the object *leaves* the view. Holding one yogurt for
  10 s registers it once; showing three yogurts one after another registers
  three. No timers-based dedup, no "same barcode within N seconds" hacks.
* Keeping this free of OpenCV makes it unit-testable with synthetic
  (time, motion, presence) sequences.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    IDLE = "idle"
    MOTION = "motion"
    SCANNING = "scanning"
    COOLDOWN = "cooldown"


class Action(str, Enum):
    NONE = "none"
    LEARN_BACKGROUND = "learn_background"   # counter is empty: adapt slowly
    RESET_BACKGROUND = "reset_background"   # lighting change / object left in view
    SCAN = "scan"                           # run barcode + YOLO on this frame
    GIVE_UP = "give_up"                     # nothing identified: unknown-item fallback


@dataclass
class Thresholds:
    motion_ratio: float = 0.02
    still_ratio: float = 0.006
    presence_ratio: float = 0.03
    lighting_ratio: float = 0.85
    settle_seconds: float = 0.35
    clear_seconds: float = 0.6
    scan_timeout: float = 2.5
    cooldown_timeout: float = 20.0

    @classmethod
    def from_config(cls, cfg) -> "Thresholds":
        return cls(**{k: getattr(cfg, k) for k in cls.__dataclass_fields__})


class ScannerStateMachine:
    def __init__(self, thresholds: Thresholds | None = None):
        self.th = thresholds or Thresholds()
        self.state = State.IDLE
        self._still_since: float | None = None
        self._clear_since: float | None = None
        self._entered_at: float = 0.0
        self.transitions: list[tuple[float, State, State]] = []  # for debugging/tests

    def _go(self, new: State, t: float) -> None:
        if new is not self.state:
            self.transitions.append((t, self.state, new))
            self.state = new
            self._entered_at = t
            self._still_since = None
            self._clear_since = None

    def step(self, t: float, motion: float, presence: float) -> Action:
        th = self.th

        if self.state is State.IDLE:
            if motion >= th.motion_ratio or presence >= th.presence_ratio:
                self._go(State.MOTION, t)
                return Action.NONE
            return Action.LEARN_BACKGROUND

        if self.state is State.MOTION:
            if motion < th.still_ratio:
                self._still_since = self._still_since if self._still_since is not None else t
            else:
                self._still_since = None
            if self._still_since is not None and t - self._still_since >= th.settle_seconds:
                if presence >= th.lighting_ratio:       # whole frame changed and is stable
                    self._go(State.IDLE, t)
                    return Action.RESET_BACKGROUND
                if presence >= th.presence_ratio:       # an object is held still
                    self._go(State.SCANNING, t)
                    return Action.SCAN
                self._go(State.IDLE, t)                 # a hand passed by
                return Action.NONE
            return Action.NONE

        if self.state is State.SCANNING:
            if motion >= th.motion_ratio:               # item moved/rotated: re-settle
                self._go(State.MOTION, t)
                return Action.NONE
            if presence < th.presence_ratio:            # item removed before we got it
                self._go(State.IDLE, t)
                return Action.NONE
            if t - self._entered_at >= th.scan_timeout:
                self._go(State.COOLDOWN, t)
                return Action.GIVE_UP
            return Action.SCAN

        # COOLDOWN
        if presence < th.presence_ratio:
            self._clear_since = self._clear_since if self._clear_since is not None else t
            if t - self._clear_since >= th.clear_seconds:
                self._go(State.IDLE, t)
                return Action.LEARN_BACKGROUND
        else:
            self._clear_since = None
        if t - self._entered_at >= th.cooldown_timeout:  # item left on the counter
            self._go(State.IDLE, t)
            return Action.RESET_BACKGROUND
        return Action.NONE

    def scan_succeeded(self, t: float) -> None:
        """Called by the scanner after an item was registered."""
        if self.state is State.SCANNING:
            self._go(State.COOLDOWN, t)
