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
| People and safety zone | ALERT while a tracked person stands in a zone that the operator draws, changes or removes | working, checked live |
| Barcodes (Code 128) | the decoded value, or UNREADABLE | working, checked live with printed labels |
| Hand cleanliness | CLEAN or DIRTY per hand, with the visible dirt boxed | working on clearly dirty hands, checked live; experimental, because less obvious dirt is often missed |

It is a prototype, not a certified safety interlock. "Dirty" means visible surface dirt and says nothing about hygiene.

| Barcodes | Hands |
|---|---|
| ![Decoded barcodes](docs/img/barcodes.jpg) | ![Dirty hands](docs/img/dirty_hands.jpg) |

The screenshots show the app with a still image in place of the camera. In the right one the model misses the second dirty hand.

## Architecture

```
camera -> newest frame -> RF-DETR (5 classes) -> threshold per class
             |                 -> people:     ByteTrack -> zone check -> ALERT / CLEAR
             |                 -> hands:      ByteTrack -> class lock -> CLEAN / DIRTY
             |                 -> dirt marks: ByteTrack, weak ones only on dirty hands
             |                 -> barcodes:   crop -> Code 128 decoder --+-> read twice -> value / UNREADABLE
             +------------------------------> Code 128 decoder --------+
```

The app (Windows) sends frames to a self-hosted Roboflow Inference server (WSL2, GPU). Detection, tracking, zones, cropping,
decoding and most of the drawing are native Workflow blocks. Custom code covers the camera, the operator page, the choice of which
barcode values to show, and a server route that keeps tracker state between HTTP requests. See [Architecture](docs/ARCHITECTURE.md).

## Results

At the default confidence of 0.70:

| Test | Result |
|---|---|
| People in warehouse photos | 59 of 65 found, 8 false boxes, AP50 0.955 |
| People close to the camera or partly out of view | 79 of 89 found, 2 false boxes, AP50 0.988 |
| Printed labels, one live session | both labels read in 53 of 57 frames, no wrong value shown |
| Simulated labels held in front of real photos | **124 of 229** codes read, no wrong value; 58 of 69 when the narrowest bar is at least 2 pixels wide |
| Dirty hands recognised, real test photos | **33 of 88**, with 6 of 332 clean hands called dirty |
| Dirty hands recognised, reserved photos | **32 of 54**, with 1 of 51 clean hands called dirty |
| Live speed on a GTX 1650 4 GB | 7.1 frames per second, 180 ms per frame |

A confidence of 0.50 recognises more dirty hands (50 of 88 and 41 of 54) and calls more clean ones dirty (20 of 332 and 6 of 51).
Large, dark dirt in good light works best. Method, reliability tests and limitations: [Validation](docs/VALIDATION.md).

## Run it

Needed: Windows 11 with WSL2 (Ubuntu 24.04), an NVIDIA GPU with 4 GB, Python 3.11, Git with Git LFS, and a USB camera. **No Roboflow
account or API key**: the trained model is in `models/onecam-v4`.

```powershell
git lfs install
git clone https://github.com/SravanA0107/OneCam.git
cd OneCam
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Type `wsl` in the same window and install the Inference server, about 8 GB:

```bash
sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64
python3 -m venv ~/onecam-inference
~/onecam-inference/bin/pip install -r deploy/edge/requirements.txt
exit
```

Set `camera.index` in `configs/app.yaml` (0 for a single camera, usually 1 for a USB camera next to a built-in one). Double-click
**`Start_OneCam.bat`** and press **Start camera**. Detection follows within a minute. Closing the last tab stops everything.

## Documentation

| Document | For |
|---|---|
| [Deployment](docs/DEPLOYMENT.md) | installation, configuration, startup verification |
| [Operation](docs/OPERATION.md) | operators: start, display, slider, zone, shutdown |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | symptoms, causes, checks and fixes |
| [Maintenance](docs/MAINTENANCE.md) | settings, Workflow and model changes, regression tests, rollback |
| [Architecture](docs/ARCHITECTURE.md) | components, data flow, Roboflow blocks, thresholds, decisions, privacy |
| [Validation](docs/VALIDATION.md) | acceptance test, measured results, requirements for production, limitations |
| [Dataset](docs/DATASET.md), [model card](models/onecam-v4/README.md) | data sources, licences, training, model |

## Repository

| Path | Content |
|---|---|
| `app/` | camera, inference loop, results, operator page, launcher |
| `workflows/`, `models/`, `configs/` | the Workflow, the trained model, the settings |
| `deploy/` | Inference server with the stateful route; Workflow sync with Roboflow |
| `training/`, `annotations/` | dataset preparation, upload, training recipe; labels and manifests without images |
| `evaluation/`, `results/` | evaluation scripts and their recorded output |
| `tests/` | automated tests: `.venv\Scripts\python.exe -m pytest` after installing `requirements-dev.txt` |

## Licence

Copyright 2026 Sravan Kumar Ananthaneni. The repository is public for evaluation: you may clone it and run it for that purpose. It
carries no open-source licence, so ask before any other use. The model in `models/onecam-v4` is under
[Apache 2.0](models/onecam-v4/LICENSE). Third-party images, annotations and packages keep their own terms, listed in
[Dataset, licences and training](docs/DATASET.md#sources-and-licences).
