#!/usr/bin/env bash
# One-shot setup for Raspberry Pi OS Bookworm (64-bit). Run from the repo root:
#   ./scripts/install.sh            # full install (barcodes + YOLO)
#   SKIP_AI=1 ./scripts/install.sh  # barcodes only, much faster install
set -euo pipefail
cd "$(dirname "$0")/.."
DIR="$PWD"

echo "==> System packages"
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-dev libzbar0 alsa-utils libgl1 libglib2.0-0 v4l-utils

echo "==> Python environment (.venv)"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip wheel
.venv/bin/pip install -r requirements.txt
if [ "${SKIP_AI:-0}" != "1" ]; then
  echo "==> YOLO (this pulls PyTorch and takes a while on a Pi)"
  .venv/bin/pip install -r requirements-ai.txt
fi

[ -f .env ] || cp .env.example .env
mkdir -p data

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
echo "Logs:   journalctl -u pantry-scanner -f"
echo "Speaker test:  aplay -l   then set AUDIO_DEVICE in .env (e.g. plughw:1,0) and"
echo "               sudo systemctl restart pantry-scanner"
