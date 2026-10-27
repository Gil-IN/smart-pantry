"""Start the web server:  python -m pantry.api"""
from __future__ import annotations

import logging

from ..config import load
from .app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    cfg = load()
    app = create_app(cfg)
    try:
        from waitress import serve  # production WSGI server, pure Python, Pi-friendly
    except ImportError:
        logging.warning("waitress not installed — using Flask's development server")
        app.run(host=cfg.host, port=cfg.port, threaded=True)
        return
    logging.info("serving on http://%s:%d", cfg.host, cfg.port)
    # SSE connections hold a thread each, so give the pool some headroom.
    # send_bytes=1: waitress otherwise holds output until ~18 KB has accumulated, which
    # silently delays the small Server-Sent Events that push new scans to the phone.
    serve(app, host=cfg.host, port=cfg.port, threads=12, channel_timeout=120, send_bytes=1)


if __name__ == "__main__":
    main()
