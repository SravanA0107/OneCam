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

Double-click `Start_OneCam.bat`. It starts the app in the background and opens http://127.0.0.1:8600 in the default browser.
Press **Start camera** on the page: the app opens the camera and starts the Inference server. The very first start also
downloads the model weights.

Close the last OneCam tab and everything ends by itself. Double-clicking again while OneCam runs only opens another tab.

## Camera and privacy

- The camera opens only after **Start camera** on the page, never by itself.
- The page sends a heartbeat every 2 s. The camera, the Inference server and its GPU memory are released on **Stop
  camera**, 3 to 4 s after the page is closed, or 8 to 9 s after the browser crashes or freezes. Any open OneCam page keeps
  the session alive, also a hidden one.
- The app itself exits 5 s after that, or after a minute if no page ever opened. If the app is killed, Windows closes the
  camera and the Inference server ends with it. The times are set under `session` in `configs/app.yaml`.
- OneCam stops only the Inference server that it started. Other programs in WSL2 are not touched, and WSL2 is never shut
  down; Windows suspends it by itself when nothing uses it.
- No picture is written to disk, and core dumps of the server are disabled. Pictures go from the app to the Inference
  server on the same machine, and not further. Only the optional Vision Events, off by default, send pictures to Roboflow.
- The Inference server does contact Roboflow to check the API key, to fetch the model and to report usage counts. Its
  metrics reporting and active-learning uploads are turned off.
- Other websites cannot start the camera or read the picture: the app accepts requests only from its own page.

## Configuration

| File | Content |
|---|---|
| `.env` | API key and server URL; ignored by git |
| `configs/app.yaml` | camera, confidence, timeouts, Workflow inputs. `disable_events: false` sends `safety_alert` Vision Events **with the camera picture** to Roboflow, at most one every 10 s while an alert lasts. The use case ID (`solution` in the Workflow) belongs to the original workspace |
| `configs/zones.yaml` | the safety zone; the page's *Edit zone* writes this file |

## Tests and evaluation

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Tests in `test_workflow.py` and the scripts in `evaluation/` need a running server without the app. Start it inside WSL2 with
`ONECAM_IDLE_EXIT_S=0 bash deploy/edge/start_edge_server.sh`. The tests are skipped without it; some also need the test images
(`ONECAM_DATA_DIR`), which are not in the repository. Expected folders, each with `images/` and `labels/`: `people/test`,
`hands_dirty/test` and `v5/test` (the enlarged test split). The evaluation commands are at the top of each file in `evaluation/`.

## Troubleshooting

| Symptom | What to do |
|---|---|
| ONECAM IS NOT RUNNING | the page outlived the app, for example because the browser had suspended the tab; run `Start_OneCam.bat` again |
| NO CAMERA SIGNAL | check `camera.index`, and that no other program holds the camera |
| INFERENCE OFFLINE or SERVER FAILED | the app starts the server again by itself; if it keeps failing, see `runtime\logs\app.log` |
| Server does not start | run `bash deploy/edge/start_edge_server.sh` inside WSL2 to see the error |
| Barcode shows UNREADABLE | hold it closer and flatter, without glare |
| About 5 FPS | the camera is sending uncompressed video; it must support MJPG at 1280x720 |
