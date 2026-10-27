"""Barcode decoding for packaged goods.

Primary decoder: pyzbar (ZBar) — fast and robust on 1-D retail codes.
Fallback decoder: OpenCV's built-in cv2.barcode — no extra system library,
so the pipeline still works if libzbar is missing.

Every result is checksum-validated. A misread EAN digit would otherwise create
a phantom product, and a phantom product is worse than a missed scan (the user
just shows the item again).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

try:
    from pyzbar import pyzbar as _pyzbar
    from pyzbar.pyzbar import ZBarSymbol

    _ZBAR_SYMBOLS = [ZBarSymbol.EAN13, ZBarSymbol.EAN8, ZBarSymbol.UPCA,
                     ZBarSymbol.UPCE, ZBarSymbol.CODE128]
except Exception:  # ImportError, or libzbar not found (raises ImportError/OSError)
    _pyzbar = None
    _ZBAR_SYMBOLS = None


@dataclass(frozen=True)
class BarcodeHit:
    code: str
    kind: str
    rect: tuple[int, int, int, int] | None = None  # x, y, w, h


def gtin_checksum_ok(code: str) -> bool:
    """Validate EAN-8 / UPC-A (12) / EAN-13 / GTIN-14 check digit."""
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    digits = [int(c) for c in code]
    body, check = digits[:-1], digits[-1]
    # weights 3,1,3,1... from the right of the body
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == check


def normalize(code: str) -> str:
    """UPC-A (12 digits) is EAN-13 with a leading 0 — store one canonical form."""
    return "0" + code if len(code) == 12 and code.isdigit() else code


def _valid(code: str, kind: str) -> bool:
    if kind.upper().startswith(("EAN", "UPC")):
        return gtin_checksum_ok(code)
    return len(code) >= 6  # CODE128: has its own internal checksum


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate without cropping corners (canvas grows to fit)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=255)


class BarcodeReader:
    def __init__(self) -> None:
        self._cv = cv2.barcode.BarcodeDetector() if hasattr(cv2, "barcode") else None
        if _pyzbar is None:
            log.warning("pyzbar/libzbar unavailable — using OpenCV barcode decoder only")

    @property
    def backends(self) -> list[str]:
        return [n for n, b in (("pyzbar", _pyzbar), ("opencv", self._cv)) if b is not None]

    def _zbar(self, gray: np.ndarray) -> list[BarcodeHit]:
        if _pyzbar is None:
            return []
        hits = []
        for r in _pyzbar.decode(gray, symbols=_ZBAR_SYMBOLS):
            code = r.data.decode("ascii", "ignore")
            hits.append(BarcodeHit(code, r.type, tuple(r.rect)))
        return hits

    def _opencv(self, gray: np.ndarray) -> list[BarcodeHit]:
        if self._cv is None:
            return []
        ok, infos, types, points = self._cv.detectAndDecodeWithType(gray)
        if not ok:
            return []
        hits = []
        for i, (code, kind) in enumerate(zip(infos, types)):
            if not code:
                continue
            rect = None
            if points is not None and len(points) > i:
                rect = tuple(int(v) for v in cv2.boundingRect(points[i].astype(np.float32)))
            hits.append(BarcodeHit(code, kind or "EAN", rect))
        return hits

    def read(self, frame: np.ndarray, thorough: bool = False) -> list[BarcodeHit]:
        """Decode retail barcodes. Cheapest passes first; stop at the first hit.

        Budget matters on a Pi 3: running every decoder at every scale on a
        720p frame measured ~2.4 s. So: one primary decoder (pyzbar when
        available), the upscale pass only on small crops (the motion-gate ROI),
        and the slow OpenCV detector only as a fallback or with thorough=True.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        primary = self._zbar if _pyzbar is not None else self._opencv
        h, w = gray.shape[:2]

        def passes():
            yield primary, gray
            # Barcode held close to the lens: decoders prefer ~2-3 px per bar module.
            if max(h, w) >= 480:
                yield primary, cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            # Barcode far away / small: upscale + unsharp mask — only cheap on a crop.
            if max(h, w) <= 800:
                up = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                blur = cv2.GaussianBlur(up, (0, 0), 2)
                yield primary, cv2.addWeighted(up, 1.6, blur, -0.6, 0)
            # Tilted barcode: ZBar scans rows and columns, so a code held at ~45° is missed.
            # Rotated copies are cheap on a crop and fix most hand-held angles.
            if max(h, w) <= 800:
                for angle in (45, -45):
                    yield primary, _rotate(gray, angle)
            if thorough and primary is not self._opencv and self._cv is not None:
                yield self._opencv, gray

        for decoder, img in passes():
            try:
                hits = [hit for hit in decoder(img) if _valid(hit.code, hit.kind)]
            except Exception as exc:  # decoder hiccups must never kill the loop
                log.debug("decoder error: %s", exc)
                hits = []
            if hits:
                seen, out = set(), []
                for hit in hits:
                    code = normalize(hit.code)
                    if code not in seen:
                        seen.add(code)
                        out.append(BarcodeHit(code, hit.kind, hit.rect))
                return out
        return []
