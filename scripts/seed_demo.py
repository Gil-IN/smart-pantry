"""Fill the database with realistic demo data (for screenshots and UI work).

    python scripts/seed_demo.py            # adds demo items + 6 months of history
    python scripts/seed_demo.py --reset    # wipes the database first
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pantry import db  # noqa: E402
from pantry.config import load  # noqa: E402
from pantry.shelf_life import DAY, PRODUCE_DAYS  # noqa: E402

FRIDGE = [  # name, source, category, shelf-life days, age in days, quantity
    ("Tomato", "yolo", "produce", 10, 9, 4),
    ("Spinach", "manual", "produce", 5, 4.5, 1),
    ("Greek yogurt", "barcode", "dairy", 14, 11, 2),
    ("Banana", "yolo", "produce", 5, 3, 5),
    ("Chicken thighs", "barcode", "meat", 3, 1, 1),
    ("Carrot", "yolo", "produce", 21, 6, 6),
    ("Cottage cheese", "barcode", "dairy", 21, 4, 1),
    ("Apple", "yolo", "produce", 30, 2, 3),
    ("Hummus", "barcode", "condiments", 10, 1, 1),
    ("Unknown item", "unknown", None, 7, 0.1, 1),
]
HISTORY = ["Tomato", "Lettuce", "Milk", "Banana", "Bread", "Cucumber", "Yogurt", "Apple", "Pepper", "Cheese"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    cfg = load()
    if args.reset and cfg.db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(cfg.db_path) + suffix).unlink(missing_ok=True)
    conn = db.open_db(cfg.db_path)
    now = db.now()
    rng = random.Random(7)

    for name, source, cat, days, age, qty in FRIDGE:
        added = int(now - age * DAY)
        db.add_item(conn, name, source, category=cat, quantity=qty, added_at=added,
                    barcode="7290000066318" if source == "barcode" else None,
                    confidence=0.82 if source == "yolo" else None,
                    expires_at=added + int(days * DAY))

    # six months of history, waste rate improving over time (the story you want to tell)
    for month_back in range(5, -1, -1):
        waste_p = 0.38 - (5 - month_back) * 0.05
        for _ in range(rng.randint(14, 22)):
            name = rng.choice(HISTORY)
            at = int(now - (month_back * 30 + rng.uniform(0, 27)) * DAY)
            if at > now:
                at = now - 3600
            item = db.add_item(conn, name, "manual", added_at=at - 5 * DAY,
                               expires_at=at + PRODUCE_DAYS.get(name.lower(), 7) * DAY)
            outcome = "wasted" if rng.random() < waste_p else "consumed"
            conn.execute("UPDATE items SET status = ?, removed_at = ? WHERE id = ?", (outcome, at, item))
            db.log_event(conn, item, outcome, 1, at=at)
    conn.commit()
    print(f"seeded {len(FRIDGE)} fridge items and 6 months of history into {cfg.db_path}")


if __name__ == "__main__":
    main()
