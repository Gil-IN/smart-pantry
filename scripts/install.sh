#!/usr/bin/env bash
# One-shot setup for Raspberry Pi OS Bookworm. Run from the repo root:
#   ./scripts/install.sh            # barcodes + produce recognition (ONNX Runtime, no PyTorch)
#   SKIP_AI=1 ./scripts/install.sh  # barcodes only
#
# Tested target: Raspberry Pi 3 Model B (1 GB) on the 64-bit OS. Also fine on Pi 4/5.
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="$PWD"
ARCH="$(uname -m)"
MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
echo "==> $MODEL ($ARCH)"

# Debian 13 "Trixie" renamed some libraries (64-bit time_t transition on 32-bit ARM):
# libzbar0 -> libzbar0t64, libglib2.0-0 -> libglib2.0-0t64. Pick whichever exists.
pick() {
  local p cand
  for p in "$@"; do
    # read into a variable first: `apt-cache | grep -q` + pipefail = false negatives (SIGPIPE)
    cand="$(apt-cache policy "$p" 2>/dev/null | awk '/Candidate:/ {print $2}')"
    if [ -n "$cand" ] && [ "$cand" != "(none)" ]; then echo "$p"; return; fi
  done
  echo "    warning: none of [$*] is available" >&2
}

# Raspbian downloads go through a mirror redirector; a stale local mirror answers 404.
# Retrying makes the redirector pick other mirrors for the missing files.
apt_install() {
  local i
  for i in 1 2 3 4; do
    if sudo apt-get install -y --fix-missing --no-install-recommends "$@"; then return 0; fi
    echo "    apt attempt $i failed (usually a stale mirror) - retrying..."
    sleep 5; sudo apt-get update -y >/dev/null || true
  done
  echo "ERROR: could not download packages. Run the script again in a few minutes." >&2
  return 1
}

echo "==> System packages"
sudo apt-get update -y
PKGS="python3-venv python3-dev alsa-utils v4l-utils $(pick libzbar0t64 libzbar0) $(pick libgl1) $(pick libglib2.0-0t64 libglib2.0-0)"
echo "    installing: $PKGS"
apt_install $PKGS

echo "==> Python environment (.venv)"
if [ "$ARCH" = "armv7l" ] || [ "$ARCH" = "armv6l" ]; then
  # 32-bit OS: PyPI has no OpenCV / ONNX Runtime wheels for 32-bit ARM. Use Debian's
  # OpenCV and let the detector fall back to OpenCV's DNN module for YOLO.
  echo "    32-bit OS detected. It works, but the 64-bit OS is faster and recommended."
  apt_install python3-opencv python3-numpy
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install --upgrade pip wheel
  grep -viE '^(opencv|numpy)' requirements.txt > /tmp/pantry-req.txt
  .venv/bin/pip install -r /tmp/pantry-req.txt
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip wheel
  .venv/bin/pip install -r requirements.txt
  if [ "${SKIP_AI:-0}" != "1" ]; then
    echo "==> ONNX Runtime for YOLO (small, no PyTorch)"
    .venv/bin/pip install -r requirements-ai.txt
  fi
fi

[ -f .env ] || cp .env.example .env
mkdir -p data models

if grep -q "Raspberry Pi 3" <<<"$MODEL"; then
  echo "==> Pi 3 detected: applying low-memory settings to .env"
  grep -q '^CAMERA_FPS=' .env || echo "CAMERA_FPS=10" >> .env
  grep -q '^IDLE_FPS=' .env   || echo "IDLE_FPS=5" >> .env
  grep -q '^SCAN_TIMEOUT=' .env || echo "SCAN_TIMEOUT=8" >> .env
  # 640x480 cuts MJPG decoding + motion cost ~3x; YOLO runs at 320 px anyway.
  grep -q '^CAMERA_WIDTH=' .env && sed -i 's/^CAMERA_WIDTH=.*/CAMERA_WIDTH=640/; s/^CAMERA_HEIGHT=.*/CAMERA_HEIGHT=480/' .env
fi

echo "==> Permissions for camera and audio"
sudo usermod -aG video,audio "$USER"

echo "==> systemd services"
for svc in pantry-api pantry-scanner; do
  sed "s|__USER__|$USER|g; s|__DIR__|$DIR|g" "systemd/$svc.service" \
    | sudo tee "/etc/systemd/system/$svc.service" >/dev/null
done
if [ "${SKIP_AI:-0}" = "1" ]; then
  sudo sed -i 's|pantry.scanner$|pantry.scanner --no-yolo|' /etc/systemd/system/pantry-scanner.service
fi
sudo systemctl daemon-reload
sudo systemctl enable --now pantry-api pantry-scanner

IP=$(hostname -I | awk '{print $1}')
echo
echo "Done. Open http://$IP:8000 on your phone (same Wi-Fi)."
echo "Logs:          journalctl -u pantry-scanner -f"
echo "Speaker:       aplay -l, then set AUDIO_DEVICE in .env (e.g. plughw:1,0)"
if [ ! -f models/yolov8n.onnx ] && [ "${SKIP_AI:-0}" != "1" ]; then
  echo
  echo "Barcode scanning works now. For fruit/vegetable recognition, export"
  echo "models/yolov8n.onnx on your laptop and copy it here — see models/README.md,"
  echo "then: sudo systemctl restart pantry-scanner"
fi
