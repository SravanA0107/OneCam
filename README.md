# OneCam

One USB camera, one RF-DETR model and one Roboflow Workflow for three inspections, on a laptop GPU.

![Three people inside the safety zone raise an alert](docs/img/safety_zone.jpg)

## Problem

A workstation often needs several visual checks: is somebody in a vehicle zone, which label is on this box, are these hands
clean. Separate systems mean separate cameras, models and integrations for the same few square metres.

## Solution

OneCam runs all three checks on every analysed frame of one camera.

| Inspection | Output | Status |
|---|---|---|
| People and safety zone | ALERT while a tracked person stands in an editable zone | working |
| Barcodes | the decoded value, or UNREADABLE; a value is never guessed | working on rendered labels, printed labels not yet tested |
| Hand cleanliness | CLEAN or DIRTY per hand, with the visible dirt boxed | experimental |

It is a prototype, not a certified safety interlock. "Dirty" means visible surface dirt and says nothing about hygiene.

| Barcodes | Hands |
|---|---|
| ![Decoded barcodes](docs/img/barcodes.jpg) | ![Dirty hands](docs/img/dirty_hands.jpg) |

The screenshots show the app with a still image in place of the camera.

## Architecture

```
camera -> newest frame -> RF-DETR (5 classes) -> split by class -> people:   ByteTrack -> zone check -> ALERT / CLEAR
                                                                -> barcodes: crop -> decoder -> value / UNREADABLE
                                                                -> hands:    ByteTrack -> class lock -> CLEAN / DIRTY
```

The app (Windows) sends frames to a self-hosted Roboflow Inference server (WSL2, GPU). Detection, tracking, zones, cropping,
decoding and drawing are native Workflow blocks. Custom code covers the camera, the operator page, and a server route that keeps
tracker state between HTTP requests. See [Architecture](docs/ARCHITECTURE.md).

## Results

| Held-out images | Result |
|---|---|
| People in warehouse photos | 62 of 65 found, AP50 0.955 |
| People close to the camera or partly out of view | 81 of 89 found, AP50 0.988 |
| Barcodes located, synthetic images | 249 of 249 |
| Printable labels decoded, rendered at 4 sizes and 2 tilts | 80 of 80 |
| Dirty hands recognised, real test photos | **53 of 88**, with 22 of 332 clean hands called dirty |
| Dirty hands recognised, reserved photos | **42 of 54**, with 7 of 51 clean hands called dirty |
| Live speed on a GTX 1650 4 GB | 8.8 frames per second, 141 ms per frame |

Large, dark dirt in good light works best. Small stains and faint soil are often missed. Method, reliability tests and
limitations: [Validation](docs/VALIDATION.md).

## Setup

Needed: Windows 11 with WSL2 (Ubuntu 24.04), an NVIDIA GPU with 4 GB and a current driver (CUDA 13), Python 3.11 and Git on Windows, and a USB camera.
**No Roboflow account or API key is needed**: the trained model is in `models/onecam-v4`, stored with Git LFS.

1. Clone, in PowerShell. Git for Windows includes Git LFS.

   ```powershell
   git lfs install
   git clone <repository url> OneCam
   cd OneCam
   ```

   `models\onecam-v4\weights.pth` must be 128 MB. If it is a tiny text file, run `git lfs pull`.

2. App, in the same window:

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Inference server, about 8 GB on disk. Type `wsl` in the same window, then:

   ```bash
   sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64
   python3 -m venv ~/onecam-inference
   ~/onecam-inference/bin/pip install -r deploy/edge/requirements.txt
   exit
   ```

4. Set `camera.index` in `configs/app.yaml`: 0 for a single camera, usually 1 for a USB camera next to a built-in one.

### Model and Workflow

- **Model:** `models/onecam-v4` holds the weights of the Roboflow training `onecam-v4/1`, unchanged. The Inference server loads the
  folder as a [local model package](https://docs.roboflow.com/deployment/self-hosted/inference-server/configuration/model-security#direct-local-packages).
  Origin, checksum and licence: [model card](models/onecam-v4/README.md).
- **Workflow:** `workflows/onecam_unified.json` is a native Roboflow Workflow. The app sends it with every request.
- The Roboflow training project and its images are private and are not needed to run OneCam.

## Run

Double-click **`Start_OneCam.bat`**. The page opens in the default browser with the camera off. Press **Start camera**; detection
follows in under a minute. The first start takes longer.

Closing the last OneCam tab stops the camera, the Inference server and the app. A refresh keeps them running.

Printable test labels are in `assets/barcodes/`; print them at 100% size.

| Symptom | What to do |
|---|---|
| NO CAMERA SIGNAL | check `camera.index`, and that no other program uses the camera |
| INFERENCE OFFLINE | the app restarts the server by itself; if that keeps failing, see `runtime\logs\app.log`. A Git LFS message there means that the weights are missing: run `git lfs pull` |
| ONECAM IS NOT RUNNING | the page outlived the app, for example in a suspended tab; run `Start_OneCam.bat` again |
| UNREADABLE | hold the label closer and flatter, without glare |
| About 5 FPS | the camera sends uncompressed video; it must support MJPG at 1280x720 |

## Development

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check .
```

Seven tests in `tests/test_workflow.py` need a running server and are skipped without one. Start it in WSL2 with
`ONECAM_IDLE_EXIT_S=0 bash deploy/edge/start_edge_server.sh`. Some of them also need the test images in `ONECAM_DATA_DIR`.

| Path | Content |
|---|---|
| `app/` | camera, inference loop, results, operator page, launcher |
| `workflows/`, `models/` | the Workflow definition and the trained model |
| `configs/` | camera, timeouts, confidence, safety zone |
| `deploy/` | Inference server with the stateful route; Workflow sync with the Roboflow workspace |
| `training/` | dataset preparation, upload and training recipe |
| `annotations/` | original labels with credits, and dataset manifests; no images |
| `evaluation/`, `results/` | evaluation scripts and their recorded output |
| `tests/` | automated tests |

Documentation: [Architecture](docs/ARCHITECTURE.md), [Validation](docs/VALIDATION.md),
[Dataset, licences and training](docs/DATASET.md).

## Licence

This repository is shared privately for evaluation and carries no open-source licence. Third-party images, annotations, models and
packages keep their own terms, listed in [Dataset, licences and training](docs/DATASET.md#sources-and-licences). The model in
`models/onecam-v4` is under Apache 2.0.
