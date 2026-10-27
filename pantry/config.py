"""Central configuration.

Every tunable lives here and can be overridden with an environment variable
(or a `.env` file in the project root). Nothing else in the codebase reads
os.environ directly, so this file is the single place to look when tuning.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass
class Config:
    # ---- paths -----------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env("PANTRY_DATA_DIR", str(ROOT / "data"))))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "pantry.db"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def sounds_dir(self) -> Path:
        return self.data_dir / "sounds"

    # ---- camera ----------------------------------------------------------
    camera_index: int = field(default_factory=lambda: _env("CAMERA_INDEX", 0))
    camera_width: int = field(default_factory=lambda: _env("CAMERA_WIDTH", 1280))
    camera_height: int = field(default_factory=lambda: _env("CAMERA_HEIGHT", 720))
    camera_fps: int = field(default_factory=lambda: _env("CAMERA_FPS", 10))

    # ---- motion gate -----------------------------------------------------
    # Frames are downscaled to this width before any motion math (cheap).
    motion_width: int = field(default_factory=lambda: _env("MOTION_WIDTH", 320))
    # Per-pixel intensity difference that counts as "changed" (0-255).
    pixel_threshold: int = field(default_factory=lambda: _env("PIXEL_THRESHOLD", 25))
    # Fraction of changed pixels frame-to-frame that counts as motion.
    motion_ratio: float = field(default_factory=lambda: _env("MOTION_RATIO", 0.02))
    # Below this frame-to-frame ratio the scene is considered still.
    still_ratio: float = field(default_factory=lambda: _env("STILL_RATIO", 0.006))
    # Fraction of pixels differing from the empty-counter background that
    # means "an object is in front of the camera".
    presence_ratio: float = field(default_factory=lambda: _env("PRESENCE_RATIO", 0.03))
    # Above this background-diff ratio we assume a global lighting change.
    lighting_ratio: float = field(default_factory=lambda: _env("LIGHTING_RATIO", 0.85))
    # How long the scene must be still before we scan (seconds).
    settle_seconds: float = field(default_factory=lambda: _env("SETTLE_SECONDS", 0.35))
    # How long the counter must be empty again before re-arming (seconds).
    clear_seconds: float = field(default_factory=lambda: _env("CLEAR_SECONDS", 0.6))
    # Max time spent trying to identify one object (seconds). Pi 3 YOLO needs ~2 frames.
    scan_timeout: float = field(default_factory=lambda: _env("SCAN_TIMEOUT", 4.0))
    # If an item is left in view this long after a scan, absorb it into the background.
    cooldown_timeout: float = field(default_factory=lambda: _env("COOLDOWN_TIMEOUT", 60.0))
    # Background learning rate while idle (0..1).
    background_alpha: float = field(default_factory=lambda: _env("BACKGROUND_ALPHA", 0.05))
    # Loop rate while idle — keeps CPU low (frames per second).
    idle_fps: float = field(default_factory=lambda: _env("IDLE_FPS", 6.0))

    # ---- detection -------------------------------------------------------
    # .onnx → ONNX Runtime, no PyTorch (default, required on a Pi 3). .pt / *_ncnn_model → Ultralytics.
    yolo_model: str = field(default_factory=lambda: _env("YOLO_MODEL", "models/yolov8n.onnx"))
    yolo_imgsz: int = field(default_factory=lambda: _env("YOLO_IMGSZ", 320))
    yolo_conf: float = field(default_factory=lambda: _env("YOLO_CONF", 0.45))
    # Save a crop + register "Unknown item" when nothing could be identified.
    unknown_fallback: bool = field(default_factory=lambda: _env("UNKNOWN_FALLBACK", True))
    # Decode barcodes from the Pi camera. Turn off for fixed-focus webcams that can't
    # resolve a barcode at hand-held distance (use the phone 📷 instead) — saves CPU.
    camera_barcodes: bool = field(default_factory=lambda: _env("CAMERA_BARCODES", True))
    # Accept a produce detection from a single frame at or above this confidence
    # (below it, the same label must win on two consecutive frames).
    yolo_single_conf: float = field(default_factory=lambda: _env("YOLO_SINGLE_CONF", 0.6))

    # ---- audio -----------------------------------------------------------
    audio_enabled: bool = field(default_factory=lambda: _env("AUDIO_ENABLED", True))
    # ALSA device for `aplay -D`, e.g. "default", "plughw:1,0" (USB speaker).
    audio_device: str = field(default_factory=lambda: _env("AUDIO_DEVICE", "default"))

    # ---- enrichment ------------------------------------------------------
    off_base_url: str = field(default_factory=lambda: _env("OFF_BASE_URL", "https://world.openfoodfacts.org"))
    off_user_agent: str = field(
        default_factory=lambda: _env("OFF_USER_AGENT", "SmartPantry/1.0 (raspberry-pi portfolio project)")
    )
    http_timeout: float = field(default_factory=lambda: _env("HTTP_TIMEOUT", 6.0))

    # ---- web -------------------------------------------------------------
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env("PORT", 8000))

    # ---- GenAI recipes ---------------------------------------------------
    # "gemini", "openai" or "mock" (offline, deterministic — great for demos/tests)
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "mock"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-5-mini"))
    recipe_urgent_items: int = field(default_factory=lambda: _env("RECIPE_URGENT_ITEMS", 3))
    recipe_staples: int = field(default_factory=lambda: _env("RECIPE_STAPLES", 5))

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.images_dir, self.sounds_dir):
            d.mkdir(parents=True, exist_ok=True)


def load() -> Config:
    cfg = Config()
    cfg.ensure_dirs()
    return cfg
