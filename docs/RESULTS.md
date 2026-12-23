# Results and limitations

Model `onecam-v4/1` at confidence 0.5; a box is correct at IoU 0.5 or higher. The files are in `results/`. "First model"
is the earlier version, trained without real dirty-hand photos.

## Detection on held-out images

`test_split_*.json` and `reserved_photos_*.json`, made with `evaluation/evaluate.py`.

| Images | Class | First model: AP50, found, false boxes | Current model: AP50, found, false boxes |
|---|---|---|---|
| **Real** warehouse photos (26) | person | 0.970, 60/65, 10 | 0.955, 62/65, 8 |
| **Real** close-up or cropped people (82) | person | 0.845, 67/89, 15 | 0.988, 81/89, 4 |
| **Real** clean-hand photos (178) | clean_hand | 0.538, 107/286, 19 | 0.877, 220/286, 21 |
| **Real** clean-hand photos (178) | person | 0.780, 93/137, 19 | 0.916, 114/137, 20 |
| **Real** dirty-hand photos (64) | dirty_hand | 0.485, 19/88, 0 | 0.737, 40/88, 3 |
| **Real** dirty-hand photos (64) | dirt_mark | 0.078, 12/220, 7 | 0.283, 41/220, 30 |
| **Real** dirty-hand photos (64) | clean_hand | 0.065, 4/11, 42 | 0.200, 8/11, 37 |
| **Real** reserved photos (51) | clean_hand | 0.347, 25/51, 32 | 0.854, 44/51, 12 |
| **Real** reserved photos (51) | dirty_hand | 0.258, 6/54, 0 | 0.842, 37/54, 5 |
| **Real** reserved photos (51) | dirt_mark | 0.034, 5/87, 9 | 0.404, 26/87, 16 |
| Synthetic barcodes (90) | barcode | 1.000, 141/141, 0 | 1.000, 141/141, 0 |
| Synthetic large barcodes (60) | barcode | 0.870, 75/108, 0 | 1.000, 108/108, 0 |
| Painted dirt on real hands (198) | dirty_hand | 0.978, 72/77, 3 | 0.954, 70/77, 2 |
| Painted dirt on real hands (198) | dirt_mark | 0.607, 111/183, 41 | 0.539, 96/183, 44 |

On the dirty-hand photos the current model still draws many false `clean_hand` boxes, mostly on hands that are dirty. On
painted dirt it is slightly worse than the first model: the price of learning from real photos.

## Clean or dirty, per hand

The operator page calls a hand dirty when a `dirty_hand` box scores at least 0.6 x the confidence setting (0.30 by
default), or when a `dirt_mark` lies inside its box. The table applies that rule to single photos; live, the page also takes
a 1.5 s majority vote. The factor 0.6 was chosen on the validation split only.

| Real photos | | First model | Current model |
|---|---|---|---|
| Test split | dirty hands called dirty | 26/88 (30%) | **53/88 (60%)** |
| Test split | clean hands called dirty | 16/332 (5%) | **22/332 (7%)** |
| Reserved set | dirty hands called dirty | 10/54 (19%) | **42/54 (78%)** |
| Reserved set | clean hands called dirty | 3/51 (6%) | **7/51 (14%)** |

Without the `dirt_mark` part, so from the `dirty_hand` box alone, the current model gets 51/88 and 21/332, and 40/54 and 7/51.

**Hand cleanliness is experimental.** It is clearly better than the first model and not reliable enough to depend on.
Misses are mostly one small stain, faint soil, or blur. False calls are mostly dark or dimly lit clean hands, and henna.

## Barcodes through the full Workflow

- Ten printable labels, rendered at four sizes and two tilts: 80/80 exact (`barcode_labels.json`).
- Synthetic test images (an earlier run; its script is not in this repository): 29 of the 30 codes that a reference
  decoder can read were returned exactly. The other is an EAN-13 code with a leading zero, returned in its 12-digit UPC-A
  form. The rest were too small or blurred, and shown as UNREADABLE.
- An A4 sheet of five labels filling the frame height at 720p is located but not readable: the bars are about one pixel
  wide. Hold one or two labels close to the camera.

These are rendered pages and not photos of printed paper.

## Box stability

`box_stability.json`: 12 clips rendered at 8 FPS from still photos, through the same Workflow without and with state kept
between frames.

| Per clip, 3 clips each | No state | State kept |
|---|---|---|
| Hand held still: box drop-outs | 2.33 | **1.00** |
| Hand held still: frames with a box | 81% | **93%** |
| Hand turning dirty: box drop-outs | 4.33 | **0.67** |
| Hand turning dirty: clean/dirty flips | 2.67 | **0** |
| Fast-moving hand: box drop-outs | 2.0 | 2.0 |
| People: box drop-outs | 0 | 0 |

The cost is that a box can stay up to 0.375 s after the object has gone. The safety alert is not delayed. State does not
help with fast-moving hands.

The clean-to-dirty change itself was recognised in only 1 of 3 clips, which is the detector limit described above.

## Speed and continuous operation

GTX 1650 4 GB laptop, live 1280x720 camera, full Workflow.

`lifecycle.json`, from `evaluation/lifecycle_test.py`: six start/stop cycles, then 2 minutes with the server killed half way.

| | |
|---|---|
| Speed | 8.8 frames per second, 141 ms per frame (medians) |
| Start camera to live detection | about 16 s; 30 to 47 s when WSL2 also has to start |
| Stop: camera released, GPU memory freed | 0.3 s, 1.3 s |
| Heartbeats end (browser crash): the same | 7.4 s, 8.4 s |
| Server killed | never shown as live meanwhile; restarted by the app and live again after 26 s |
| CPU | app 0.24 cores, server 0.95 cores |
| Memory while live | app 140 MB, server 2.2 GB, GPU 849 MiB |
| App after six cycles | the same threads, handles and memory as after the first, within 2 MB |

`launcher.json`, from `evaluation/launcher_test.py`: `Start_OneCam.bat` with a real Chrome, one run per case. Seconds until each
part was gone:

| | Camera | Inference server | App |
|---|---|---|---|
| Last tab closed during detection | 3.6 | 4.6 | 8.6 |
| Browser killed | 6.2 | 7.2 | 12.3 |
| Tab closed while the server was still starting | 4.3 | 4.3 | 8.5 |
| App killed | 2.1 | 3.1 | 2.5 |

GPU memory was free within 15 s in every case. Four refreshes and closing one of two tabs left the session running. Launching
again before, during and after the shutdown always gave a working app. An unrelated WSL2 process named like an Inference server
was not touched.

Separate manual check, made before the launcher was added. In a hidden window for 6.5 minutes, detection kept
running and memory stayed flat. In that time the app made no connection to another machine. The server's largest single
connection to Roboflow's services sent 6 kB, too little for camera pictures, and no picture file was written in WSL2.

The view was nearly empty in these runs; with several barcodes or hands in view it is slower (about 7 FPS in the screenshots,
which were taken with a browser running on the same machine).

An earlier build also ran for 4.8 hours at 5 FPS (86,598 frames) and recovered by itself from two server timeouts. No
recording of that run is in this repository.

## How the data was split

- The training set has 3,373 images, with 446 for validation. The test split has 705 images and was enlarged after training.
- Real dirty-hand photos were assigned to a split by photographer, so nobody's photos are in both training and test.
- Near-duplicates were removed across splits by perceptual hash. Barcode values are unique to one split.
- The 51 reserved Wikimedia photos were never trained on or uploaded.
- Training used Roboflow's cloud with native online augmentation (flip, affine, brightness, saturation, exposure, blur, greyscale).

The scripts that collected and labelled the photos are not part of this repository.

## Limitations

1. The test sets are small. One photo can move a rate by several points, and no confidence intervals are given.
2. Synthetic results are optimistic, because training data came from the same generators.
3. A few clean-hand test images from the Universe datasets are neighbouring video frames of training images, so those
   numbers are slightly optimistic. The reserved set is not affected.
4. Part of the person ground truth was added by a pretrained RF-DETR model and then reviewed.
5. "Dirty" means visible surface dirt. The system says nothing about germs or sanitation compliance.
6. This is a demonstration prototype, not a certified safety interlock.
