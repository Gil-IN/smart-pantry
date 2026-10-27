"""REST API + static web app, served by the Pi on the local network.

Run:  python -m pantry.api        → http://<pi-ip>:8000
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from flask import Flask, Response, abort, g, jsonify, request, send_file, send_from_directory

from .. import db
from ..config import ROOT, Config, load
from ..services import recipes as chef
from ..shelf_life import DAY, PRODUCE_DAYS, days_left, emoji_for, freshness, urgency_level

log = logging.getLogger("pantry.api")
WEB_DIR = ROOT / "web"
PREVIEW = Path("/dev/shm/pantry_live.jpg")
SCANNER_STALE_S = 10


def serialize(item: dict, now: int) -> dict:
    fresh = freshness(item["added_at"], item["expires_at"], now)
    left = days_left(item["expires_at"], now)
    emoji = emoji_for(item["name"], item.get("category"), item.get("source"))
    return {
        **item,
        "image_url": f"/images/{item['image_path']}" if item.get("image_path") else None,
        "freshness": None if fresh is None else round(fresh, 3),
        "days_left": left,
        "level": urgency_level(fresh, left),
        "emoji": emoji,
    }


def create_app(cfg: Config | None = None) -> Flask:
    cfg = cfg or load()
    app = Flask(__name__, static_folder=None)
    app.config["PANTRY"] = cfg
    app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # phone photos
    c = db.open_db(cfg.db_path)  # create schema + seed staples on first run
    c.close()

    # ------------------------------------------------------------------ plumbing
    def conn():
        if "db" not in g:
            g.db = db.connect(cfg.db_path)
        return g.db

    @app.teardown_appcontext
    def _close(_exc):
        c = g.pop("db", None)
        if c is not None:
            c.close()

    def body() -> dict:
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    def item_or_404(item_id: int) -> dict:
        item = db.get_item(conn(), item_id)
        if not item:
            abort(404, description=f"item {item_id} not found")
        return item

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(409)
    def _err(e):
        return jsonify(error=getattr(e, "description", str(e))), e.code

    # ------------------------------------------------------------------ items
    @app.get("/api/items")
    def list_items():
        status = request.args.get("status", "active")
        if status not in ("active", "consumed", "wasted"):
            abort(400, description="bad status")
        now = db.now()
        return jsonify([serialize(i, now) for i in db.list_items(conn(), status)])

    @app.post("/api/items")
    def add_item():
        d = body()
        name = str(d.get("name", "")).strip()
        if not name:
            abort(400, description="name is required")
        try:
            days = float(d.get("days") or PRODUCE_DAYS.get(name.lower(), 7))
            qty = max(1, int(d.get("quantity") or 1))
        except (TypeError, ValueError):
            abort(400, description="days/quantity must be numbers")
        item_id = db.add_item(conn(), name[:80], "manual", category=d.get("category"),
                              quantity=qty, expires_at=db.now() + int(days * DAY))
        return jsonify(serialize(db.get_item(conn(), item_id), db.now())), 201

    @app.patch("/api/items/<int:item_id>")
    def edit_item(item_id: int):
        item = item_or_404(item_id)
        d = body()
        fields: dict = {}
        if "name" in d:
            name = str(d["name"]).strip()[:80]
            if not name:
                abort(400, description="name cannot be empty")
            fields["name"] = name
            if item["source"] == "unknown":          # naming an unknown item
                fields["source"] = "manual"
                if "days_left" not in d and name.lower() in PRODUCE_DAYS:
                    fields["expires_at"] = item["added_at"] + PRODUCE_DAYS[name.lower()] * DAY
                    fields["category"] = "produce"
        try:
            if "days_left" in d:
                fields["expires_at"] = db.now() + int(float(d["days_left"]) * DAY)
            if "quantity" in d:
                fields["quantity"] = max(1, int(d["quantity"]))
        except (TypeError, ValueError):
            abort(400, description="days_left/quantity must be numbers")
        if not fields:
            abort(400, description="nothing to update")
        db.update_item(conn(), item_id, **fields)
        return jsonify(serialize(db.get_item(conn(), item_id), db.now()))

    def _resolve(item_id: int, outcome: str):
        item_or_404(item_id)
        try:
            db.resolve_item(conn(), item_id, outcome)
        except LookupError as exc:
            abort(409, description=str(exc))
        return jsonify(serialize(db.get_item(conn(), item_id), db.now()))

    @app.post("/api/items/<int:item_id>/consume")
    def consume(item_id: int):
        return _resolve(item_id, "consumed")

    @app.post("/api/items/<int:item_id>/waste")
    def waste(item_id: int):
        return _resolve(item_id, "wasted")

    @app.post("/api/items/<int:item_id>/restore")
    def restore(item_id: int):
        item_or_404(item_id)
        try:
            db.restore_item(conn(), item_id)
        except LookupError as exc:
            abort(409, description=str(exc))
        return jsonify(serialize(db.get_item(conn(), item_id), db.now()))

    @app.delete("/api/items/<int:item_id>")
    def discard(item_id: int):
        item = db.discard_item(conn(), item_id)
        if not item:
            abort(404)
        if item.get("image_path"):
            still_used = conn().execute("SELECT 1 FROM items WHERE image_path = ?",
                                        (item["image_path"],)).fetchone()
            cached = conn().execute("SELECT 1 FROM barcode_cache WHERE payload LIKE ?",
                                    (f'%{item["image_path"]}%',)).fetchone()
            if not still_used and not cached:
                (cfg.images_dir / item["image_path"]).unlink(missing_ok=True)
        return jsonify(ok=True)

    # ------------------------------------------------------------------ stats
    @app.get("/api/stats")
    def stats():
        months = db.monthly_stats(conn(), int(request.args.get("months", 6)))
        this_month = time.strftime("%Y-%m")
        current = next((m for m in months if m["month"] == this_month),
                       {"month": this_month, "consumed": 0, "wasted": 0, "waste_rate": 0.0})
        now = db.now()
        active = [serialize(i, now) for i in db.list_items(conn(), "active")]
        return jsonify(
            months=months,
            current=current,
            top_wasted=db.top_wasted(conn(), this_month),
            active_count=len(active),
            expiring_soon=sum(1 for i in active if i["level"] == "red"),
        )

    # ------------------------------------------------------------------ staples
    @app.get("/api/staples")
    def staples():
        return jsonify(db.list_staples(conn()))

    @app.post("/api/staples")
    def add_staple():
        name = str(body().get("name", "")).strip()
        if not name:
            abort(400, description="name is required")
        db.add_staple(conn(), name[:40])
        return jsonify(db.list_staples(conn())), 201

    @app.delete("/api/staples/<int:staple_id>")
    def del_staple(staple_id: int):
        if not db.delete_staple(conn(), staple_id):
            abort(404)
        return jsonify(db.list_staples(conn()))

    # ------------------------------------------------------------------ recipes
    @app.post("/api/recipes")
    def make_recipes():
        try:
            result = chef.generate(cfg, conn())
        except chef.RecipeError as exc:
            return jsonify(error=str(exc)), 502
        except Exception as exc:  # network errors etc.
            log.exception("recipe generation failed")
            return jsonify(error=f"Recipe service unavailable: {exc}"), 502
        db.kv_set(conn(), "last_recipes", result)
        return jsonify(result)

    @app.get("/api/recipes/last")
    def last_recipes():
        value, _ = db.kv_get(conn(), "last_recipes")
        return jsonify(value or {})

    # ------------------------------------------------------------------ phone scan
    def registry():
        if "REGISTRY" not in app.config:
            from ..services.registry import Registry
            app.config["REGISTRY"] = Registry(cfg)
        return app.config["REGISTRY"]

    @app.post("/api/scan")
    def scan_photo():
        """Fallback scanner: a photo taken with the phone's camera (autofocus) is
        decoded here with the same decoder and registered like a camera scan."""
        import cv2
        import numpy as np

        from ..vision.barcode import BarcodeReader, _rotate

        f = request.files.get("photo")
        if f is None:
            abort(400, description="send the picture as multipart field 'photo'")
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            abort(400, description="that file is not an image")
        h, w = img.shape[:2]
        if max(h, w) > 2000:  # keep a Pi 3 fast and within memory
            s_ = 2000 / max(h, w)
            img = cv2.resize(img, (int(w * s_), int(h * s_)), interpolation=cv2.INTER_AREA)
        reader = BarcodeReader()
        hits = reader.read(img, thorough=True)
        for angle in (45, -45):
            if hits:
                break
            hits = reader.read(_rotate(img, angle))
        if not hits:
            return jsonify(error="No barcode found. Fill the frame with the barcode, keep it sharp, and try again."), 422
        ids = [registry().register_barcode(hit.code, img, hit.rect) for hit in hits]
        now = db.now()
        return jsonify(items=[serialize(db.get_item(conn(), i), now) for i in ids]), 201

    @app.post("/api/recipes/cook")
    def cook():
        ids = body().get("item_ids")
        if not isinstance(ids, list) or not ids:
            abort(400, description="item_ids must be a non-empty list")
        results, skipped = [], []
        for raw in ids:
            try:
                results.append(db.consume_units(conn(), int(raw), 1, via="recipe"))
            except (LookupError, TypeError, ValueError):
                skipped.append(raw)
        return jsonify(used=results, skipped=skipped)

    # ------------------------------------------------------------------ status & live updates
    @app.get("/api/status")
    def status():
        value, ts = db.kv_get(conn(), "scanner", {})
        online = bool(ts) and db.now() - ts <= SCANNER_STALE_S and value.get("state") != "stopped"
        return jsonify(scanner={**(value or {}), "online": online, "updated_at": ts},
                       llm_provider=cfg.llm_provider, preview=PREVIEW.exists())

    @app.get("/api/stream")
    def stream():
        """Server-Sent Events: pushes a 'change' message whenever the ledger moves."""
        def gen():
            c = db.connect(cfg.db_path)
            try:
                last = db.last_event_id(c)
                yield "retry: 3000\n\n"
                idle = 0
                while True:
                    evs = db.events_since(c, last)
                    if evs:
                        last = evs[-1]["id"]
                        payload = [{"id": e["id"], "item_id": e["item_id"], "type": e["type"]} for e in evs]
                        yield f"event: change\ndata: {json.dumps(payload)}\n\n"
                        idle = 0
                    else:
                        idle += 1
                        if idle >= 15:
                            yield ": keep-alive\n\n"
                            idle = 0
                    time.sleep(1)
            finally:
                c.close()
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/preview.jpg")
    def preview():
        if not PREVIEW.exists():
            abort(404, description="start the scanner with --debug to enable the live preview")
        resp = send_file(PREVIEW, mimetype="image/jpeg", max_age=0)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    # ------------------------------------------------------------------ files
    @app.get("/images/<path:name>")
    def images(name: str):
        return send_from_directory(cfg.images_dir, name, max_age=86400 * 30)

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html", max_age=0)

    @app.get("/<path:name>")
    def static_files(name: str):
        if name.startswith("api/"):
            abort(404)
        return send_from_directory(WEB_DIR, name, max_age=0)

    return app
