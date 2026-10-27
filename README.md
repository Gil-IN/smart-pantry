# Smart Pantry

**An edge-AI kitchen inventory on a Raspberry Pi.** Hold groceries up to a webcam on the counter when you get home: barcodes and fresh produce are recognised on-device, a beep confirms each item, and your phone shows what's in the fridge with a freshness bar that drains as food ages. Swipe right when you ate something, left when you threw it out, and the Pi turns that into a monthly food-waste report. When things are about to spoil, an LLM suggests recipes that use them up.

<p>
  <img src="docs/screenshots/fridge.png" width="200" alt="Fridge grid with freshness bars">
  <img src="docs/screenshots/swipe.png" width="200" alt="Swiping an item away as wasted">
  <img src="docs/screenshots/chef.png" width="200" alt="Recipe suggestions for expiring items">
  <img src="docs/screenshots/stats.png" width="200" alt="Monthly waste report">
</p>

---

## Why a counter-top scanner and not a camera in the fridge

The obvious design is a camera inside the fridge. It fails on two physics problems no model can fix: **occlusion** (the yoghurt behind the milk is invisible) and **lighting** (the fridge is dark when the door is closed, and blown out when it opens). This project moves the sensing to the one moment where every item is visible, well lit and handled one at a time: *unpacking the shopping*. The camera acts like a self-checkout register for the kitchen.

That choice drives the rest of the design: a single Pi and a cheap USB webcam, no buttons, no extra sensors, and a UX that has to work with your hands full.

## Architecture

```mermaid
flowchart LR
  subgraph Pi["Raspberry Pi"]
    CAM[USB webcam] --> CAP[Threaded capture<br/>latest frame only]
    CAP --> MOT[Motion gate<br/>~2 ms/frame]
    MOT --> SM{State machine}
    SM -- "object held still" --> BC[Barcode<br/>pyzbar → OpenCV]
    SM -- "no barcode" --> YOLO[YOLOv8n · ONNX Runtime<br/>produce]
    BC --> REG[Registry]
    YOLO --> REG
    REG -- beep --> SPK[Speaker]
    REG -- async --> OFF[(OpenFoodFacts)]
    REG --> DB[(SQLite · WAL)]
    API[Flask API + web app] <--> DB
    API -- "3 urgent items + staples" --> LLM[(Gemini / OpenAI)]
  end
  PHONE[Phone browser] <-- "REST + Server-Sent Events" --> API
```

Two independent processes share one SQLite file:

| Process | Job | Why separate |
|---|---|---|
| `pantry.scanner` | camera → motion gate → identify → register → beep | Inference is CPU-heavy and blocking. Keeping it out of the web server means the UI never stutters and a vision crash never takes the app down. |
| `pantry.api` | REST API, live event stream, serves the web app | Lightweight; restarts in a second. |

SQLite runs in **WAL mode** so the scanner can write while the API reads. The API learns about new scans by tailing an append-only `events` table and pushes them to the phone over **Server-Sent Events**, so items pop into the grid while you're still unpacking.

## The scanner pipeline

The core engineering problem is *when* to run the expensive models. Running YOLO on every frame would cook a Pi and still give bad results, because most frames show a moving hand with motion blur.

```
IDLE ──motion / presence──▶ MOTION ──still for 0.35 s──▶ SCANNING
  ▲                           │ (nothing left in view)        │ found / gave up
  │◀──────────────────────────┘                               ▼
  └──────────── counter empty for 0.6 s ──────────────── COOLDOWN
```

The motion gate computes two cheap signals on a blurred 320-px grayscale frame:

- **motion**: pixels that changed since the *previous frame*. It is high while a hand moves and near zero when an item is held still.
- **presence**: pixels that differ from a learned *background* (the empty counter). It is high while anything is in view.

These two signals give three useful behaviours:

- **Scan only sharp frames.** Barcode and YOLO run only in `SCANNING`, on a frame where an object is present *and* still.
- **Count each item once, without timers.** `COOLDOWN` waits until the object *leaves* the view. Holding one yoghurt for 10 s registers it once, and showing three yoghurts in a row registers three. There is no fragile "same barcode within N seconds" logic.
- **Recover on its own.** A lights-on event (the whole frame changes, then holds) resets the background. An item left on the counter is absorbed into the background after 60 s.

The state machine is pure logic with no OpenCV and no I/O, so it is unit-tested with synthetic `(time, motion, presence)` sequences.

**Identification order**

Both detectors work on the **region of interest** taken from the presence mask, not the whole frame. On a Pi 3 that cuts barcode decoding to a fraction of the full-frame cost, and YOLO sees the item larger at the same input size.

1. **Barcode first.** It is fast and exact. pyzbar is the primary decoder and OpenCV's `cv2.barcode` is the fallback. Frames are tried at 1×, 0.5× (code close to the lens) and 1.5× sharpened (code far away). Every EAN/UPC result is **checksum-validated**, because a misread digit would create a phantom product, which is worse than asking you to show the item again.
2. **YOLOv8n for produce.** A label must win on **two consecutive frames** (temporal consensus) before it is accepted. Several boxes of the same class become one entry with a quantity, so three apples are stored as "Apple ×3". The bounding box is cropped and saved, so the app shows *your* tomato and not a stock photo.
3. **Unknown fallback.** If nothing is recognised within 4 s, the object is cropped using the presence mask and saved as "Unknown item" with a different tone. You name it in the app once, and naming it "avocado" applies the avocado shelf life automatically.

**Latency.** The beep happens as soon as the row is written. A new barcode is stored right away as a placeholder, and the OpenFoodFacts lookup and product-photo download run on a background worker that updates the row afterwards. Lookups are cached in SQLite, so re-scanning the same product is instant and works offline. Failed lookups are retried every 5 minutes.

**Audio states:** ding-ding means saved, one mid tone means saved as unknown, a low buzz means error, and a chime means the scanner started. The tones are synthesised to WAV at first run, so the repo contains no binary assets, and they play through `aplay` in a detached process so audio never blocks the vision loop.

## Data model and statistics

`items` holds the current state. `events` is an append-only ledger (`added`, `consumed`, `wasted`, `restored`, ...) where each entry carries a quantity.

- **Waste statistics come from the ledger, not from item rows.** "Undo" deletes the ledger entry, so stats can never drift from reality.
- **Partial use is tracked.** "I cooked this" on a 3-carrot entry logs 1 carrot consumed and leaves 2 in the fridge.
- **Mis-scans can be removed cleanly.** "Delete mis-scan" removes an item without counting it as eaten or wasted.

**Freshness** is the continuous fraction of shelf life remaining: `(expires_at − now) / (expires_at − added_at)`. The UI maps it straight to a hue from green (120°) to red (0°).

- **Produce** gets defaults per class.
- **Packaged goods** map OpenFoodFacts category tags to a shelf life. Tags are matched most-specific-first, so yoghurt gets 14 days rather than the generic dairy value.
- **Any item** can be edited in the app.

## GenAI recipes, treated as an untrusted component

The Chef button sends the 3 most urgent items (with their database IDs) and up to 5 pantry staples to Gemini or OpenAI and asks for JSON. The response is **validated field by field**:

- IDs the model invents are dropped.
- Recipes that use no real item are dropped.
- Malformed output is retried once, then shown as a clear error.

This validation is what makes it safe to wire "I cooked this" straight into the database. With no API key, a built-in `mock` provider generates template recipes, so the demo works offline.

## Hardware

- **Raspberry Pi 3 Model B (1 GB RAM)** — the target this was built for — or any Pi 4/5. Use Raspberry Pi OS Bookworm **64-bit** (Lite is enough). A 32-bit OS works too, with a slower YOLO fallback. Put a heatsink on the SoC: a Pi 3 throttles at about 80 °C, and the app's Scanner sheet shows the live CPU temperature.
- **Any UVC USB webcam.** 720p is plenty. Point it at a plain patch of counter about 30–50 cm away.
- **Any speaker** that ALSA can see: USB, 3.5 mm or HDMI.
- **No buttons and no extra sensors.**

### Designing for a 1 GB Raspberry Pi 3

| Constraint | Decision |
|---|---|
| 1 GB RAM: PyTorch alone would eat most of it | YOLO is exported to **ONNX on a laptop or Colab**. The Pi runs only **ONNX Runtime** (about 15 MB), so there is no PyTorch on the device. Train and export in the cloud, infer at the edge. |
| 4× Cortex-A53 at 1.2 GHz | 320×320 model input. The motion gate keeps the heavy models off 95%+ of frames, and detectors only see the object's region of interest. |
| Thermal throttling (passive cooling) | Idle loop capped at 5–6 fps. The CPU temperature is reported in the heartbeat and shown in the app. |
| USB 2.0 bus shared with Ethernet | The camera runs MJPG at 10 fps. A dedicated thread always serves the latest frame, so slow inference never reads a stale buffer. |
| No PyPI wheels on the 32-bit OS | `install.sh` detects the architecture. It uses Debian's OpenCV, and the detector falls back to OpenCV DNN for the ONNX model. |

## Quick start (Raspberry Pi)

```bash
git clone <this repo> smart-pantry && cd smart-pantry
./scripts/install.sh                 # or: SKIP_AI=1 ./scripts/install.sh  (barcodes only)
```

The script installs system packages and a virtualenv, applies Pi-3 settings if it detects one, and enables two systemd services that start on boot. Open `http://<pi-ip>:8000` on your phone and add it to your home screen. **Barcode scanning works immediately.**

**Produce recognition** needs `models/yolov8n.onnx`, exported once on a laptop or in Colab. It takes two minutes; see [models/README.md](models/README.md).

**Speaker setup:** run `aplay -l` to list devices, set `AUDIO_DEVICE` in `.env` (for example `plughw:1,0`), then run `sudo systemctl restart pantry-scanner`.

**Recipe setup:** set `LLM_PROVIDER=gemini` with `GEMINI_API_KEY=...` (or `openai` with `OPENAI_API_KEY=...`) in `.env`, then run `sudo systemctl restart pantry-api`.

**Tuning the motion gate:**

```bash
sudo systemctl stop pantry-scanner
.venv/bin/python -m pantry.scanner --debug
```

`--debug` draws the state, the motion and presence ratios and the presence mask on the live view. It also publishes the frame to the app's **Scanner** sheet, so you can tune without a monitor. All thresholds are in `.env` (see `pantry/config.py`).

**Measuring it:** run `.venv/bin/python scripts/benchmark.py`. If YOLO is too slow on a Pi 3, re-export with `--imgsz 256`, set `YOLO_IMGSZ=256` and compare. On a Pi 4/5 with Ultralytics installed, `export_model.py --format ncnn` is another option.

## Develop on a laptop (no Pi, no camera)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/seed_demo.py --reset        # demo fridge + 6 months of history
python -m pantry.api                       # http://localhost:8000
python -m pantry.scanner --debug           # optional: uses your laptop webcam
python -m unittest discover -s tests -t .  # 58 tests, no hardware needed
```

## Benchmarks

Run `python scripts/benchmark.py` on the Pi and paste the output here. It reports median and worst-case latency per stage plus CPU temperature before and after. Reference numbers from a development laptop (x86-64):

| Stage | Median (ms) | Worst (ms) |
|---|---:|---:|
| Motion gate (320 px, blur, 2 diffs) | 1.8 | 2.5 |
| Barcode decode (OpenCV, no code in view) | 26.2 | 31.7 |

The motion gate is one to two orders of magnitude cheaper than identification. That gap is the whole argument for gating: while idle, the loop runs at 8 fps on the gate alone.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/items?status=active` | Inventory, sorted by urgency, with `freshness`, `days_left` and `level` |
| POST | `/api/items` | Add by hand: `{name, days?, quantity?}` |
| PATCH | `/api/items/:id` | Rename, change `days_left` or `quantity` |
| POST | `/api/items/:id/consume`, `/waste`, `/restore` | Swipe right, swipe left, undo |
| DELETE | `/api/items/:id` | Delete a mis-scan (not counted in stats) |
| GET | `/api/stats` | This month, last 6 months, top wasted |
| POST | `/api/recipes` | Generate recipes for the most urgent items |
| POST | `/api/recipes/cook` | `{item_ids}`: deduct one unit of each |
| GET/POST/DELETE | `/api/staples` | Pantry staples used by the recipe generator |
| GET | `/api/status` | Scanner heartbeat (state, fps, YOLO latency) |
| GET | `/api/stream` | Server-Sent Events: inventory changes |

## Project layout

```
pantry/
  config.py            every tunable, overridable from .env
  db.py                SQLite schema, ledger, stats
  shelf_life.py        shelf-life defaults, freshness math
  audio.py             synthesised tones, non-blocking playback
  scanner.py           the scanner service (main loop)
  vision/
    camera.py          threaded capture, auto-reconnect
    motion.py          motion + presence signals
    state_machine.py   IDLE → MOTION → SCANNING → COOLDOWN
    barcode.py         pyzbar + OpenCV, checksum validation
    detector.py        YOLOv8n: ONNX Runtime / OpenCV DNN / Ultralytics
  services/
    registry.py        hits → rows, async enrichment
    openfoodfacts.py   barcode lookup
    recipes.py         LLM prompt, validation, providers
  api/app.py           Flask REST + SSE + static web app
web/                   vanilla JS mobile web app, no build step
models/                where the exported yolov8n.onnx goes (not committed)
scripts/               install, demo seed, model export, benchmark
systemd/               service units
tests/                 unit, integration and end-to-end tests (synthetic camera, rendered EAN-13s)
```

## Limitations and next steps

- **The stock YOLOv8n (COCO) knows only five produce classes:** banana, apple, orange, broccoli and carrot. Anything else goes through the unknown-item flow. The next step is to **fine-tune YOLOv8n on a produce dataset** and drop the exported model in via `YOLO_MODEL`. The detector automatically accepts every class of a custom model.
- **YOLOv8 weights are AGPL-3.0 (Ultralytics),** which is why they are not committed. Keep that licence in mind if this ever becomes a commercial product.
- **Shelf-life values are conservative household defaults, not food-safety guidance.** Every item can be edited.
- **The web app is local-network only, with no authentication.** Put it behind a VPN such as Tailscale before exposing it outside the home.

## License

MIT
