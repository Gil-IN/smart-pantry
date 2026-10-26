# Models

The scanner looks for `models/yolov8n.onnx` (set `YOLO_MODEL` in `.env` to change it). The file is not committed: model weights don't belong in git, and the YOLOv8 weights carry their own AGPL-3.0 licence.

Without the model, barcode scanning works normally and produce goes through the "unknown item" flow.

## Option A — laptop (Windows, macOS or Linux)

```bash
pip install -r requirements-export.txt
python scripts/export_model.py
scp models/yolov8n.onnx models/yolov8n.names.json pi@<pi-ip>:~/smart-pantry/models/
ssh pi@<pi-ip> sudo systemctl restart pantry-scanner
```

## Option B — Google Colab (nothing to install locally)

Run this in a notebook cell:

```python
!pip -q install ultralytics onnx
from ultralytics import YOLO
YOLO("yolov8n.pt").export(format="onnx", imgsz=320, opset=12, simplify=True)
from google.colab import files; files.download("yolov8n.onnx")
```

Copy the downloaded `yolov8n.onnx` into this folder on the Pi.

## Why not export on the Pi?

Exporting needs PyTorch. On a Raspberry Pi 3 (1 GB RAM), installing and loading PyTorch competes with the camera, the scanner and the OS for memory. The Pi only needs the runtime (ONNX Runtime, about 15 MB). This split is also how production edge deployments work: train and export in the cloud, run inference on the device.
