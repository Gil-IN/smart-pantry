"""SQLite data layer shared by the scanner process and the web API.

Design notes
------------
* Two independent processes (scanner + API) write to the same file, so the
  database runs in WAL mode with a busy timeout. Readers never block writers.
* Timestamps are integer UNIX seconds (UTC). Freshness math stays trivial and
  timezone handling is pushed to the edges (SQL `localtime`, browser JS).
* `items` holds current state. `events` is an append-only ledger
  (added / consumed / wasted / ...) with a quantity. Waste statistics are
  computed from the ledger, and "undo" simply deletes the ledger entry, so
  statistics can never drift from reality.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    source        TEXT    NOT NULL CHECK (source IN ('barcode', 'yolo', 'unknown', 'manual')),
    barcode       TEXT,
    category      TEXT,
    image_path    TEXT,                 -- file name inside data/images
    quantity      INTEGER NOT NULL DEFAULT 1 CHECK (quantity >= 0),
    confidence    REAL,
    added_at      INTEGER NOT NULL,
    expires_at    INTEGER,
    status        TEXT    NOT NULL DEFAULT 'active'
                          CHECK (status IN ('active', 'consumed', 'wasted')),
    removed_at    INTEGER,
    enriched      INTEGER NOT NULL DEFAULT 1   -- 0 while a barcode lookup is pending
);
CREATE INDEX IF NOT EXISTS idx_items_status_exp ON items (status, expires_at);

CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id   INTEGER,
    type      TEXT    NOT NULL,   -- added | updated | consumed | wasted | restored | discarded
    quantity  INTEGER NOT NULL DEFAULT 0,
    at        INTEGER NOT NULL,
    meta      TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_type_at ON events (type, at);

CREATE TABLE IF NOT EXISTS staples (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name  TEXT NOT NULL UNIQUE COLLATE NOCASE
);

CREATE TABLE IF NOT EXISTS barcode_cache (
    barcode     TEXT PRIMARY KEY,
    payload     TEXT NOT NULL,      -- JSON from OpenFoodFacts (trimmed)
    fetched_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS kv (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  INTEGER NOT NULL
);
"""

DEFAULT_STAPLES = ["olive oil", "salt", "black pepper", "garlic", "onion", "rice", "pasta", "eggs"]

ITEM_COLUMNS = {
    "name", "source", "barcode", "category", "image_path", "quantity", "confidence",
    "added_at", "expires_at", "status", "removed_at", "enriched",
}


def now() -> int:
    return int(time.time())


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init(conn: sqlite3.Connection, seed_staples: bool = True) -> None:
    conn.executescript(SCHEMA)
    if seed_staples and conn.execute("SELECT COUNT(*) FROM staples").fetchone()[0] == 0:
        conn.executemany("INSERT OR IGNORE INTO staples (name) VALUES (?)", [(s,) for s in DEFAULT_STAPLES])
    conn.commit()


def open_db(path: str | Path) -> sqlite3.Connection:
    conn = connect(path)
    init(conn)
    return conn


# --------------------------------------------------------------------------- events

def log_event(conn, item_id: int | None, type_: str, quantity: int = 0,
              meta: dict | None = None, at: int | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO events (item_id, type, quantity, at, meta) VALUES (?, ?, ?, ?, ?)",
        (item_id, type_, quantity, at or now(), json.dumps(meta) if meta else None),
    )
    return cur.lastrowid


def events_since(conn, last_id: int, limit: int = 100) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM events WHERE id > ? ORDER BY id LIMIT ?", (last_id, limit)
    ).fetchall()
    return [dict(r) for r in rows]


def last_event_id(conn) -> int:
    return conn.execute("SELECT COALESCE(MAX(id), 0) FROM events").fetchone()[0]


# --------------------------------------------------------------------------- items

def add_item(conn, name: str, source: str, *, barcode: str | None = None,
             category: str | None = None, image_path: str | None = None,
             quantity: int = 1, confidence: float | None = None,
             expires_at: int | None = None, enriched: bool = True,
             added_at: int | None = None) -> int:
    ts = added_at or now()
    cur = conn.execute(
        """INSERT INTO items (name, source, barcode, category, image_path, quantity,
                              confidence, added_at, expires_at, enriched)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (name, source, barcode, category, image_path, quantity, confidence, ts,
         expires_at, int(enriched)),
    )
    item_id = cur.lastrowid
    log_event(conn, item_id, "added", quantity, {"source": source}, at=ts)
    conn.commit()
    return item_id


def get_item(conn, item_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    return dict(row) if row else None


def list_items(conn, status: str = "active") -> list[dict]:
    rows = conn.execute(
        """SELECT * FROM items WHERE status = ?
           ORDER BY expires_at IS NULL, expires_at ASC, added_at DESC""",
        (status,),
    ).fetchall()
    return [dict(r) for r in rows]


def update_item(conn, item_id: int, log: bool = True, **fields: Any) -> None:
    bad = set(fields) - ITEM_COLUMNS
    if bad:
        raise ValueError(f"unknown item columns: {bad}")
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE items SET {cols} WHERE id = ?", (*fields.values(), item_id))
    if log:
        log_event(conn, item_id, "updated", 0, {"fields": sorted(fields)})
    conn.commit()


def resolve_item(conn, item_id: int, outcome: str) -> int:
    """Swipe right (consumed) / left (wasted). Returns the ledger event id."""
    if outcome not in ("consumed", "wasted"):
        raise ValueError(outcome)
    item = get_item(conn, item_id)
    if not item or item["status"] != "active":
        raise LookupError(f"item {item_id} is not active")
    ts = now()
    conn.execute("UPDATE items SET status = ?, removed_at = ? WHERE id = ?", (outcome, ts, item_id))
    ev = log_event(conn, item_id, outcome, item["quantity"], at=ts)
    conn.commit()
    return ev


def restore_item(conn, item_id: int) -> None:
    """Undo the last swipe: remove its ledger entry and reactivate the item."""
    item = get_item(conn, item_id)
    if not item or item["status"] == "active":
        raise LookupError(f"item {item_id} is not resolved")
    last = conn.execute(
        """SELECT id FROM events WHERE item_id = ? AND type IN ('consumed', 'wasted')
           ORDER BY id DESC LIMIT 1""",
        (item_id,),
    ).fetchone()
    if last:
        conn.execute("DELETE FROM events WHERE id = ?", (last["id"],))
    conn.execute("UPDATE items SET status = 'active', removed_at = NULL WHERE id = ?", (item_id,))
    log_event(conn, item_id, "restored")
    conn.commit()


def consume_units(conn, item_id: int, units: int = 1, via: str = "recipe") -> dict:
    """Deduct units of an item (used by 'I cooked this'). Marks consumed at 0."""
    item = get_item(conn, item_id)
    if not item or item["status"] != "active":
        raise LookupError(f"item {item_id} is not active")
    used = min(units, item["quantity"])
    remaining = item["quantity"] - used
    ts = now()
    if remaining == 0:
        conn.execute(
            "UPDATE items SET quantity = 0, status = 'consumed', removed_at = ? WHERE id = ?",
            (ts, item_id),
        )
    else:
        conn.execute("UPDATE items SET quantity = ? WHERE id = ?", (remaining, item_id))
    log_event(conn, item_id, "consumed", used, {"via": via}, at=ts)
    conn.commit()
    return {"id": item_id, "used": used, "remaining": remaining}


def discard_item(conn, item_id: int) -> dict | None:
    """Hard-delete a mis-scan. Not counted in statistics."""
    item = get_item(conn, item_id)
    if not item:
        return None
    conn.execute("DELETE FROM events WHERE item_id = ? AND type IN ('consumed', 'wasted')", (item_id,))
    conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
    log_event(conn, item_id, "discarded")
    conn.commit()
    return item


# --------------------------------------------------------------------------- stats

def monthly_stats(conn, months: int = 6) -> list[dict]:
    rows = conn.execute(
        """SELECT strftime('%Y-%m', at, 'unixepoch', 'localtime') AS month,
                  SUM(CASE WHEN type = 'consumed' THEN quantity ELSE 0 END) AS consumed,
                  SUM(CASE WHEN type = 'wasted'   THEN quantity ELSE 0 END) AS wasted
           FROM events WHERE type IN ('consumed', 'wasted')
           GROUP BY month ORDER BY month DESC LIMIT ?""",
        (months,),
    ).fetchall()
    out = []
    for r in reversed(rows):
        total = (r["consumed"] or 0) + (r["wasted"] or 0)
        out.append({
            "month": r["month"],
            "consumed": r["consumed"] or 0,
            "wasted": r["wasted"] or 0,
            "waste_rate": round((r["wasted"] or 0) / total, 3) if total else 0.0,
        })
    return out


def top_wasted(conn, month: str, limit: int = 5) -> list[dict]:
    rows = conn.execute(
        """SELECT i.name AS name, SUM(e.quantity) AS quantity
           FROM events e JOIN items i ON i.id = e.item_id
           WHERE e.type = 'wasted'
             AND strftime('%Y-%m', e.at, 'unixepoch', 'localtime') = ?
           GROUP BY lower(i.name) ORDER BY quantity DESC LIMIT ?""",
        (month, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- staples

def list_staples(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM staples ORDER BY name")]


def add_staple(conn, name: str) -> int | None:
    cur = conn.execute("INSERT OR IGNORE INTO staples (name) VALUES (?)", (name.strip(),))
    conn.commit()
    return cur.lastrowid if cur.rowcount else None


def delete_staple(conn, staple_id: int) -> bool:
    cur = conn.execute("DELETE FROM staples WHERE id = ?", (staple_id,))
    conn.commit()
    return cur.rowcount > 0


# --------------------------------------------------------------------------- caches / kv

def cache_get(conn, barcode: str, max_age_days: int = 90) -> dict | None:
    row = conn.execute("SELECT payload, fetched_at FROM barcode_cache WHERE barcode = ?", (barcode,)).fetchone()
    if not row or now() - row["fetched_at"] > max_age_days * 86400:
        return None
    return json.loads(row["payload"])


def cache_put(conn, barcode: str, payload: dict) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO barcode_cache (barcode, payload, fetched_at) VALUES (?, ?, ?)",
        (barcode, json.dumps(payload), now()),
    )
    conn.commit()


def kv_set(conn, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO kv (key, value, updated_at) VALUES (?, ?, ?)",
        (key, json.dumps(value), now()),
    )
    conn.commit()


def kv_get(conn, key: str, default: Any = None) -> tuple[Any, int | None]:
    row = conn.execute("SELECT value, updated_at FROM kv WHERE key = ?", (key,)).fetchone()
    if not row:
        return default, None
    return json.loads(row["value"]), row["updated_at"]


def rows(items: Iterable[sqlite3.Row]) -> list[dict]:
    return [dict(r) for r in items]
