# Setup

Two processes on one Windows laptop, both on loopback only: Roboflow Inference in WSL2 (`127.0.0.1:9001`, GPU) and the
OneCam app on Windows (`127.0.0.1:8600`). Tested with Windows 11, Ubuntu 24.04 in WSL2, Python 3.11 (Windows) and
3.12 (WSL2), GTX 1650 4 GB, and a Logitech Brio 105.

## 1. Inference server (once, inside WSL2)

```bash
python3 -m venv ~/onecam-inference
~/onecam-inference/bin/pip install torch==2.15.0 torchvision==0.29.2
~/onecam-inference/bin/pip install inference==1.11.0 inference-models==0.45.0
```

These are the versions of the tested environment; installing them on a second machine has not been tested. Choose the
torch build that matches your NVIDIA driver.

## 2. App (once, in PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Put your key in `.env` as `ROBOFLOW_API_KEY`. The model `onecam-v4/1` is private, so the key must belong to its
workspace. To use another model with the same five classes, add `model_id` under `inference.workflow_inputs` in
`configs/app.yaml`.

Set `camera.index` in `configs/app.yaml`: 1 is a USB camera next to a built-in one, 0 is usually right for a single camera.

## 3. Run

```powershell
powershell -ExecutionPolicy Bypass -File deploy\start.ps1
```

Then open http://127.0.0.1:8600. `deploy\stop.ps1` stops both processes and `deploy\restart.ps1` restarts them. The first
start downloads the model weights, which takes about a minute.

## Configuration

| File | Content |
|---|---|
| `.env` | API key and server URL; ignored by git |
| `configs/app.yaml` | camera, confidence, timeouts, Workflow inputs. `disable_events: false` sends `safety_alert` Vision Events, at most one every 10 s while an alert lasts. The use case ID (`solution` in the Workflow) belongs to the original workspace |
| `configs/zones.yaml` | the safety zone; the page's *Edit zone* writes this file |

## Tests and evaluation

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Tests in `test_workflow.py` need the running server and are skipped without it; some also need the test images
(`ONECAM_DATA_DIR`), which are not in the repository. Expected folders, each with `images/` and `labels/`: `people/test`,
`hands_dirty/test` and `v5/test` (the enlarged test split). The evaluation commands are at the top of each file in `evaluation/`.

## Troubleshooting

| Symptom | What to do |
|---|---|
| NO CAMERA SIGNAL | check `camera.index`, and that no other program holds the camera |
| INFERENCE OFFLINE | run `deploy\start.ps1`; the app reconnects by itself |
| Server does not start | run `bash deploy/edge/start_edge_server.sh` inside WSL2 to see the error |
| Barcode shows UNREADABLE | hold it closer and flatter, without glare |
| About 5 FPS | the camera is sending uncompressed video; it must support MJPG at 1280x720 |
