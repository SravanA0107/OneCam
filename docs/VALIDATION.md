# Validation

Model `onecam-v4/1`, the weights in `models/onecam-v4`, at confidence 0.5. A box is correct at IoU 0.5 or higher. All figures come from the files in `results/`; the
command that made each file is at the top of its script in `evaluation/`. "First model" is the previous version, trained without
real photos of dirty hands.

## Detection

`test_split_*.json` and `reserved_photos_*.json`. Cells show AP50, objects found, and false boxes.

| Images | Class | First model | Current model |
|---|---|---|---|
| Real warehouse photos (26) | person | 0.970, 60/65, 10 | 0.955, 62/65, 8 |
| Real close-up or cropped people (82) | person | 0.845, 67/89, 15 | 0.988, 81/89, 4 |
| Real clean-hand photos (178) | clean_hand | 0.538, 107/286, 19 | 0.877, 220/286, 21 |
| Real clean-hand photos (178) | person | 0.780, 93/137, 19 | 0.916, 114/137, 20 |
| Real dirty-hand photos (64) | dirty_hand | 0.485, 19/88, 0 | 0.737, 40/88, 3 |
| Real dirty-hand photos (64) | dirt_mark | 0.078, 12/220, 7 | 0.283, 41/220, 30 |
| Real dirty-hand photos (64) | clean_hand | 0.065, 4/11, 42 | 0.200, 8/11, 37 |
| Reserved real photos (51) | clean_hand | 0.347, 25/51, 32 | 0.854, 44/51, 12 |
| Reserved real photos (51) | dirty_hand | 0.258, 6/54, 0 | 0.842, 37/54, 5 |
| Reserved real photos (51) | dirt_mark | 0.034, 5/87, 9 | 0.404, 26/87, 16 |
| Synthetic barcodes (90) | barcode | 1.000, 141/141, 0 | 1.000, 141/141, 0 |
| Synthetic large barcodes (60) | barcode | 0.870, 75/108, 0 | 1.000, 108/108, 0 |
| Painted dirt on real hands (198) | dirty_hand | 0.978, 72/77, 3 | 0.954, 70/77, 2 |
| Painted dirt on real hands (198) | dirt_mark | 0.607, 111/183, 41 | 0.539, 96/183, 44 |

On dirty-hand photos the current model still draws many false `clean_hand` boxes, mostly on hands that are dirty. On painted dirt it
is slightly worse than the first model.

## Clean or dirty, per hand

A hand counts as dirty when a `dirty_hand` box reaches 0.6 x the confidence setting, or when a `dirt_mark` lies inside its box. The
factor 0.6 was chosen on the validation split. The table applies the rule to single photos; the live page also votes over 1.5 s.

| Real photos | | First model | Current model |
|---|---|---|---|
| Test split | dirty hands called dirty | 26/88 (30%) | **53/88 (60%)** |
| Test split | clean hands called dirty | 16/332 (5%) | **22/332 (7%)** |
| Reserved photos | dirty hands called dirty | 10/54 (19%) | **42/54 (78%)** |
| Reserved photos | clean hands called dirty | 3/51 (6%) | **7/51 (14%)** |

This is not reliable enough to depend on, and the feature is therefore marked experimental. Misses are mostly a single small stain,
faint soil, or blur. False calls are mostly dark or dimly lit clean hands, and henna.

## Barcodes through the full Workflow

- `barcode_labels.json`: ten printable labels, rendered at four sizes and two tilts, 80 of 80 exact.
- `barcode_decoding.json`: 141 synthetic codes, most of them small or blurred. All were located. A reference decoder can read 30; the
  Workflow returned 29 of those exactly. The other is an EAN-13 code with a leading zero, returned as its 12-digit UPC-A
  equivalent. The remaining codes are reported as UNREADABLE. The script of this earlier run is not in the repository.
- An A4 sheet of five labels that fills the frame height is located but not readable at 720p: a bar is about one pixel wide.

These are rendered images, not photos of printed paper.

## Box stability

`box_stability.json`: 12 clips rendered at 8 frames per second from still photos (three per kind), without and with state between
frames. Mean per clip:

| | No state | State kept |
|---|---|---|
| Hand held still: box changes (drop-outs and returns) | 2.33 | **1.00** |
| Hand held still: frames with a box | 81% | **93%** |
| Hand turning dirty: box changes | 4.33 | **0.67** |
| Hand turning dirty: clean/dirty flips | 2.67 | **0** |
| Fast-moving hand: box changes | 2.0 | 2.0 |
| People: box changes | 0 | 0 |

A box can stay up to 0.375 s after the object has gone; the safety alert is not delayed. The change from clean to dirty was
recognised in only 1 of 3 clips, which is the limit of the detector.

## Speed and reliability

GTX 1650 4 GB laptop, live 1280x720 camera, full Workflow, nearly empty view. With several barcodes or hands it is slower, about
7 frames per second.

`runtime.json`: six sessions, then two minutes with the server killed half way.

| | |
|---|---|
| Speed (medians) | 8.8 frames per second, 141 ms per frame |
| Start to live detection | about 16 s; 30 to 47 s when WSL2 also has to start |
| Stop: camera released, GPU memory freed | 0.3 s, 1.3 s |
| Server killed | never shown as live meanwhile; live again after 26 s |
| CPU | app 0.24 cores, server 0.95 cores |
| Memory | app 140 MB, server 2.2 GB, GPU 849 MiB |
| App after six sessions | same threads and handles, memory within 2 MB |

`launcher.json`: `Start_OneCam.bat` with Chrome, one run per case. Seconds until each part was gone:

| | Camera | Inference server | App |
|---|---|---|---|
| Last tab closed during detection | 3.6 | 4.6 | 8.6 |
| Browser killed | 6.2 | 7.2 | 12.3 |
| Tab closed while the server was starting | 4.3 | 4.3 | 8.5 |
| App killed | 2.1 | 3.1 | 2.5 |

GPU memory was free within 15 s in every case. Refreshing, and closing one of two tabs, left the session running. An unrelated WSL2
process named like an Inference server was not affected.

## What was verified, and what needs Roboflow

| Function | Status | Live Roboflow access |
|---|---|---|
| App, launcher, sessions, camera handling | automated tests, `launcher.json`, `runtime.json` | offline |
| Dataset preparation | byte-identical rebuild from the original inputs | offline, except that person labels need the Inference server and an API key |
| Annotation records and manifests | automated tests | offline |
| Dataset upload | mocked API tests, the real client against a local stub, and a dry run over all 4,487 images. **This version of the script has not uploaded to Roboflow** | write access |
| Training | recorded run in `training.json`; not repeated | write access and credits |
| Detection, Workflow and speed figures | measured on the local server | offline |
| Comparing the saved Workflow (`deploy/sync_workflow.py --check`) | identical to the repository when last checked | workspace access |
| Setup from a fresh clone | new clone, new Python environments on Windows and in WSL2, empty caches, no API key: the five launcher cases pass, and the server downloads nothing from Roboflow. Done on the author's laptop, **not yet on a second computer** | offline |

## Manual checks with the live camera

| Check | Status |
|---|---|
| People detection | verified manually by the author |
| Dirty-hand detection | verified manually by the author |
| Physical (printed) barcodes | **pending** |

These were functional checks. No counts were recorded, so they add no accuracy figure to the ones above.

## Limitations

1. The test sets are small. One photo can move a rate by several points, and no confidence intervals are given.
2. Synthetic results are optimistic, because the training data came from the same generators.
3. Some clean-hand test images from the Universe datasets are video frames next to training frames, so those figures are slightly
   optimistic. The reserved photos are not affected.
4. Part of the person ground truth was added by a pretrained RF-DETR model, which favours RF-DETR.
5. The real hand photos, including the reserved ones, were labelled by an AI assistant without an independent human check, so the
   hand figures measure agreement with those labels.
6. Tested with one camera, one laptop and one room.
7. "Dirty" means visible surface dirt, not germs or sanitation compliance.
8. This is a prototype, not a certified safety interlock.
