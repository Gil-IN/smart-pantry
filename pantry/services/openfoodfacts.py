"""OpenFoodFacts barcode lookup (free, no API key).

Results are cached in SQLite, so re-scanning the same milk brand next week is
instant and works with the Wi-Fi down.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import requests

log = logging.getLogger(__name__)

FIELDS = "product_name,product_name_en,generic_name,brands,quantity,image_front_small_url,image_front_url,image_url,categories_tags"


@dataclass
class ProductInfo:
    barcode: str
    name: str
    brand: str | None = None
    quantity: str | None = None
    image_url: str | None = None
    categories_tags: list[str] = field(default_factory=list)
    found: bool = True

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "ProductInfo":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


def parse_product(barcode: str, payload: dict) -> ProductInfo | None:
    if not payload or payload.get("status") != 1 or not payload.get("product"):
        return None
    p = payload["product"]
    name = (p.get("product_name") or p.get("product_name_en") or p.get("generic_name") or "").strip()
    brand = (p.get("brands") or "").split(",")[0].strip() or None
    if not name:
        name = f"{brand} product" if brand else f"Product {barcode}"
    return ProductInfo(
        barcode=barcode,
        name=name,
        brand=brand,
        quantity=p.get("quantity") or None,
        image_url=p.get("image_front_small_url") or p.get("image_front_url") or p.get("image_url"),
        categories_tags=p.get("categories_tags") or [],
    )


class OpenFoodFacts:
    def __init__(self, base_url: str, user_agent: str, timeout: float = 6.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        # OFF asks every client to identify itself with a descriptive User-Agent.
        self.session.headers["User-Agent"] = user_agent

    def lookup(self, barcode: str) -> ProductInfo | None:
        """Returns ProductInfo, a not-found ProductInfo, or None on network failure."""
        url = f"{self.base_url}/api/v2/product/{barcode}.json"
        try:
            r = self.session.get(url, params={"fields": FIELDS}, timeout=self.timeout)
            if r.status_code == 404:
                return ProductInfo(barcode, f"Product {barcode}", found=False)
            r.raise_for_status()
            info = parse_product(barcode, r.json())
            return info or ProductInfo(barcode, f"Product {barcode}", found=False)
        except (requests.RequestException, ValueError) as exc:
            log.warning("OpenFoodFacts lookup failed for %s: %s", barcode, exc)
            return None

    def download(self, url: str) -> bytes | None:
        try:
            r = self.session.get(url, timeout=self.timeout)
            r.raise_for_status()
            if not r.headers.get("content-type", "").startswith("image/"):
                return None
            return r.content
        except requests.RequestException as exc:
            log.warning("image download failed: %s", exc)
            return None
