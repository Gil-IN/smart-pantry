"""Turns scanner hits into inventory rows.

Latency matters for UX: the beep should come within a fraction of a second.
So a barcode is written immediately (from cache if possible, otherwise as a
placeholder) and the slow network enrichment (OpenFoodFacts + product photo)
runs on a background worker that updates the row afterwards. The web app
picks up the change through the event stream.
"""
from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import db
from ..shelf_life import DAY, DEFAULT_PACKAGED_DAYS, classify_packaged, produce_days
from .openfoodfacts import OpenFoodFacts, ProductInfo

log = logging.getLogger(__name__)


def save_image(images_dir: Path, image: np.ndarray | bytes, max_side: int = 480) -> str | None:
    """Save a crop (BGR array) or downloaded bytes as JPEG; return the file name."""
    if isinstance(image, (bytes, bytearray)):
        arr = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    else:
        arr = image
    if arr is None or arr.size == 0:
        return None
    h, w = arr.shape[:2]
    scale = max_side / float(max(h, w))
    if scale < 1:
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    name = f"{uuid.uuid4().hex[:16]}.jpg"
    cv2.imwrite(str(images_dir / name), arr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return name


def crop_bbox(frame: np.ndarray, bbox: tuple[int, int, int, int] | None, pad: float = 0.1) -> np.ndarray:
    if not bbox:
        return frame
    x, y, w, h = bbox
    H, W = frame.shape[:2]
    px, py = int(w * pad), int(h * pad)
    crop = frame[max(0, y - py):min(H, y + h + py), max(0, x - px):min(W, x + w + px)]
    return crop if crop.size else frame


class Registry:
    def __init__(self, cfg, off: OpenFoodFacts | None = None):
        self.cfg = cfg
        self.conn = db.open_db(cfg.db_path)
        self.off = off or OpenFoodFacts(cfg.off_base_url, cfg.off_user_agent, cfg.http_timeout)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="enrich")

    # ------------------------------------------------------------------ barcode
    def register_barcode(self, code: str, frame: np.ndarray | None = None,
                         bbox: tuple[int, int, int, int] | None = None) -> int:
        cached = db.cache_get(self.conn, code)
        if cached:
            info = ProductInfo.from_dict(cached)
            category, days = classify_packaged(info.categories_tags)
            image = cached.get("_image_file")
            if not image and frame is not None:
                image = save_image(self.cfg.images_dir, crop_bbox(frame, bbox))
            item_id = db.add_item(self.conn, info.name, "barcode", barcode=code, category=category,
                                  image_path=image, expires_at=db.now() + days * DAY)
            log.info("barcode %s → %s (cache)", code, info.name)
            return item_id

        image = save_image(self.cfg.images_dir, crop_bbox(frame, bbox)) if frame is not None else None
        item_id = db.add_item(self.conn, f"Product {code}", "barcode", barcode=code, image_path=image,
                              expires_at=db.now() + DEFAULT_PACKAGED_DAYS * DAY, enriched=False)
        self._pool.submit(self._enrich_safe, item_id, code)
        return item_id

    def _enrich_safe(self, item_id: int, code: str) -> None:
        try:
            self.enrich(item_id, code)
        except Exception:  # never let a worker exception disappear silently
            log.exception("enrichment failed for item %s", item_id)

    def enrich(self, item_id: int, code: str) -> bool:
        conn = db.open_db(self.cfg.db_path)  # worker thread gets its own connection
        try:
            info = self.off.lookup(code)
            if info is None:            # offline — retried later by retry_pending()
                return False
            payload = info.to_dict()
            fields: dict = {"enriched": 1}
            if info.found:
                category, days = classify_packaged(info.categories_tags)
                item = db.get_item(conn, item_id)
                if item is None:
                    return False
                fields.update(name=info.name, category=category,
                              expires_at=item["added_at"] + days * DAY)
                if info.image_url:
                    blob = self.off.download(info.image_url)
                    image = save_image(self.cfg.images_dir, blob) if blob else None
                    if image:
                        fields["image_path"] = image
                        payload["_image_file"] = image
            db.cache_put(conn, code, payload)
            db.update_item(conn, item_id, **fields)
            log.info("barcode %s → %s", code, info.name if info.found else "not in OpenFoodFacts")
            return True
        finally:
            conn.close()

    def retry_pending(self) -> int:
        rows = self.conn.execute(
            "SELECT id, barcode FROM items WHERE enriched = 0 AND status = 'active' AND barcode IS NOT NULL"
        ).fetchall()
        for r in rows:
            self._pool.submit(self._enrich_safe, r["id"], r["barcode"])
        return len(rows)

    # ------------------------------------------------------------------ produce
    def register_produce(self, label: str, detections: list, frame: np.ndarray) -> int:
        best = max(detections, key=lambda d: d.confidence)
        image = save_image(self.cfg.images_dir, best.crop(frame))
        name = label.capitalize()
        item_id = db.add_item(self.conn, name, "yolo", category="produce", image_path=image,
                              quantity=len(detections), confidence=round(best.confidence, 3),
                              expires_at=db.now() + produce_days(label) * DAY)
        log.info("produce %s ×%d (%.2f)", label, len(detections), best.confidence)
        return item_id

    # ------------------------------------------------------------------ unknown
    def register_unknown(self, frame: np.ndarray, bbox: tuple[int, int, int, int] | None) -> int:
        image = save_image(self.cfg.images_dir, crop_bbox(frame, bbox))
        item_id = db.add_item(self.conn, "Unknown item", "unknown", image_path=image,
                              expires_at=db.now() + 7 * DAY)
        log.info("unknown item saved (#%s) — name it in the app", item_id)
        return item_id

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.conn.close()
