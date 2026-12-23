# OneCam

**One USB camera, one RF-DETR model, one Roboflow Workflow, three inspections on every frame.** Runs locally on a laptop
GPU through self-hosted Roboflow Inference.

![Three people inside the safety zone raise an alert](docs/img/safety_zone.jpg)

| Inspection | What it does | Status |
|---|---|---|
| People and safety zone | detects and tracks people; raises an alert while anyone stands in an editable zone | working |
| Barcodes | finds each code and decodes it; if it cannot be read it says UNREADABLE and never guesses | working |
| Hand cleanliness | marks hands as clean or dirty and boxes the visible dirt | **experimental** |

This is a demonstration prototype, not a certified safety interlock.

| Barcodes | Hands |
|---|---|
| ![Decoded barcodes](docs/img/barcodes.jpg) | ![Dirty hands](docs/img/dirty_hands.jpg) |

The screenshots show the real app and Workflow with a still image in place of the camera. The hand photo is a test photo
that the model gets right; many it does not, as the numbers below show.

## Results

| Held-out images | Result |
|---|---|
| People in warehouse photos | 62 of 65 found, AP50 0.955 |
| People close to the camera or partly out of view | 81 of 89 found, AP50 0.988 |
| Barcodes located (synthetic images) | 249 of 249 |
| Printable labels decoded (rendered at 4 sizes, 2 tilts) | 80 of 80 exact |
| **Dirty hands recognised, real test photos** | **53 of 88**, and 22 of 332 clean hands wrongly called dirty |
| **Dirty hands recognised, reserved photos** | **42 of 54**, and 7 of 51 clean hands wrongly called dirty |
| Live speed on a GTX 1650 4 GB | about 9 FPS, 141 ms per frame |

Large, dark dirt in good light works best. Small stains and faint soil are often missed.
[Full results and limitations](docs/RESULTS.md)

## How it works

```
camera -> newest frame -> RF-DETR (5 classes) -> split by class -> people:   ByteTrack -> zone check -> ALERT / CLEAR
                                                                -> barcodes: crop -> native decoder -> value / UNREADABLE
                                                                -> hands:    ByteTrack -> class lock -> CLEAN / DIRTY
```

The classes are `person`, `barcode`, `clean_hand`, `dirty_hand` and `dirt_mark`. Detection, tracking, zones, cropping,
decoding and drawing are native Workflow blocks. The main custom piece is a small server route that keeps Workflow state
between frames, because the standard HTTP route resets the trackers on every request.
[Architecture](docs/ARCHITECTURE.md)

## Run it

You need Windows 11 with WSL2, an NVIDIA GPU, Python 3.11, a USB camera, and a Roboflow API key with access to the
private model. [Setup guide](docs/SETUP.md)

Double-click **`Start_OneCam.bat`**. It opens the page in your browser with the camera **off**. Press **Start camera**;
detection follows in under a minute.

There is nothing to stop: close the last OneCam tab and the camera, the Inference server and the app shut down within
seconds. A refresh keeps everything running, and a browser crash shuts it down too.
[Camera and privacy](docs/SETUP.md#camera-and-privacy)

Printable test labels are in `assets/barcodes/`; print them at 100% size.

## Repository

| Path | Content |
|---|---|
| `app/` | camera, inference loop, result handling, operator page |
| `workflows/onecam_unified.json` | the Workflow |
| `Start_OneCam.bat` | the launcher |
| `deploy/edge/` | Inference server with the stateful route |
| `evaluation/`, `results/` | evaluation scripts and their recorded output |
| `tests/` | `python -m pytest -q`; most need no camera, GPU or network |

Image sources and licences: [ATTRIBUTION.md](ATTRIBUTION.md)
