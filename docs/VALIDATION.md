# Validation

The final build: model `onecam-v4/1` in `models/onecam-v4`, the Workflow in `workflows/`, confidence 0.70 as in `configs/app.yaml`,
unless stated otherwise. A box is correct at IoU 0.5 or higher. All figures come from the files in `results/`; the command that made
each file is at the top of its script in `evaluation/`.

## Site acceptance test

Do this after installation, after every update, and after moving the camera, in the light and at the distances of daily use, with
people who were not involved in the setup. Write the counts down; they are the reference for the next test. The limits are proposals.
The customer and the engineer agree on them before the test.

| # | Test | Procedure | Pass |
|---|---|---|---|
| 1 | Zone alert | 20 entries from all sides, by at least 3 people, with their usual clothing; stand 2 s each | 20 alerts, none before the feet reach the zone |
| 2 | Zone clear | leave the zone after each entry; then 10 min of normal work beside it | clears within 2 s; no false alert |
| 3 | No zone | press Remove zone while a person stands in the zone; restart OneCam; draw the zone again | the alert ends at once, NO SAFETY ZONE is shown before and after the restart, the alert returns with the new zone |
| 4 | Barcodes | 20 different production labels, 3 s each at the working distance | at least 19 correct, **0 wrong** |
| 5 | Barcode refusal | 5 damaged, covered or too distant labels | no value, or UNREADABLE |
| 6 | Hands | 20 clean and 20 clearly dirty hands of different people, 3 s each | record both rates. Used as a hint only, see the limitations |
| 7 | Background | 10 min without hands or labels in view | record the false boxes; adjust the slider if there are any |
| 8 | Camera loss | unplug the camera for 10 s | CAMERA DISCONNECTED or RECONNECTING within 5 s, then no boxes, recovers by itself |
| 9 | Server loss | run `wsl -e pkill -f onecam-inference/bin/uvicorn` | INFERENCE OFFLINE within 2 s, then no boxes, live again within a minute |
| 10 | Shutdown | close the tab | camera light off and ports 8600 and 9001 free after 15 s |

**State of this delivery.** The functions behind tests 1, 2 and 4 to 7 were checked by the author, without counting. Test 3 was
added afterwards. It is covered by automated tests and was done on the page with the real server, with a photo of two people in place
of the camera. Tests 8 to 10 are covered by automated tests and measured runs, listed below. The counted test on a customer site has
not been done.

## Live test with the camera

Final manual test by the author on 23 December 2026, with the USB camera and printed labels: people, clean hands, dirty hands, dirt
marks and printed Code 128 labels all worked satisfactorily. In one 45-second session of that test the app also wrote down its
numbers, without pictures (`live_session.json`):

| Printed label, 92 mm wide | Frames | Read | Read from the detector's box | Value shown | Detector score, median and highest |
|---|---|---|---|---|---|
| `PALLET-00251` | 35 | 31 | 31 | 34 | 0.20, 0.89 |
| `SKU-10482` | 22 | 22 | 20 | 21 | 0.09, 0.16 |

- The detector's boxes were usable, but its scores were low. A single threshold of 0.70 for all classes would have passed 3 of these
  57 frames. That is why barcodes have their own threshold and are confirmed by the decoder.
- In 3 frames the decoder also returned a wrong value, `PALLET-z."P`, whose check character happens to fit. It was not shown. The rule
  for two values on one label was tightened afterwards; replaying the recorded numbers gives the same display in all 276 frames.

This is one person, two labels, one camera and one room. It shows that the functions work, not how accurate they are.

## Detection

`test_split_*.json` and `reserved_photos_*.json`. "First model" is the previous version, trained without real photos of dirty hands.

| Images | Class | AP50, first model | AP50 | Found at 0.70 | False boxes at 0.70 |
|---|---|---|---|---|---|
| Real warehouse photos (26) | person | 0.970 | 0.955 | 59/65 | 8 |
| Real close-up or cropped people (82) | person | 0.845 | 0.988 | 79/89 | 2 |
| Real clean-hand photos (178) | clean_hand | 0.538 | 0.877 | 199/286 | 11 |
| Real clean-hand photos (178) | person | 0.780 | 0.916 | 98/137 | 9 |
| Real dirty-hand photos (64) | dirty_hand | 0.485 | 0.737 | 33/88 | 1 |
| Real dirty-hand photos (64) | dirt_mark | 0.078 | 0.283 | 14/220 | 4 |
| Real dirty-hand photos (64) | clean_hand | 0.065 | 0.200 | 7/11 | 25 |
| Reserved real photos (51) | clean_hand | 0.347 | 0.854 | 39/51 | 9 |
| Reserved real photos (51) | dirty_hand | 0.258 | 0.842 | 31/54 | 2 |
| Reserved real photos (51) | dirt_mark | 0.034 | 0.404 | 22/87 | 7 |
| Synthetic barcodes (90) | barcode | 1.000 | 1.000 | 140/141 | 0 |
| Synthetic large barcodes (60) | barcode | 0.870 | 1.000 | 108/108 | 0 |
| Painted dirt on real hands (198) | dirty_hand | 0.978 | 0.954 | 67/77 | 2 |
| Painted dirt on real hands (198) | dirt_mark | 0.607 | 0.539 | 58/183 | 18 |

The table applies 0.70 to every class. The Workflow uses lower thresholds for barcodes and for dirt on dirty hands
([thresholds](ARCHITECTURE.md#confidence-per-class)), so it shows more of those. On dirty-hand photos the model still draws false
`clean_hand` boxes, mostly on hands that are dirty.

## Clean or dirty, per hand

A hand counts once a hand box reaches the confidence. It is dirty when a `dirty_hand` box on it reaches 0.6 x the confidence, or when
a `dirt_mark` at the confidence lies inside its box. The factor 0.6 was chosen on the validation split. The table applies the rule to
single photos; the live page also votes over 1.5 s.

| Real photos | | Confidence 0.70 (default) | Confidence 0.50 |
|---|---|---|---|
| Test split | dirty hands called dirty | **33/88 (38%)** | 50/88 (57%) |
| Test split | clean hands called dirty | **6/332 (2%)** | 20/332 (6%) |
| Reserved photos | dirty hands called dirty | **32/54 (59%)** | 41/54 (76%) |
| Reserved photos | clean hands called dirty | **1/51 (2%)** | 6/51 (12%) |

The default avoids false alarms and false hands in the background, and misses more dirty hands in return. Neither setting is
reliable enough to depend on, and the feature is therefore marked experimental. Misses are mostly a single small stain, faint soil, or
blur. False calls are mostly dark or dimly lit clean hands, and henna.

## Barcodes through the full Workflow

`barcode_scenes.json`: 100 simulated views at webcam distances, tilts, light and focus. The printable labels are pasted into real test
photos, and every fifth view has no label. An earlier test on a plain grey background read everything and did not predict the
behaviour on paper; this one replaces it. It is still a simulation.

| | Codes | Value shown | Shown as UNREADABLE |
|---|---|---|---|
| All | 229 | 124 (54%) | 97 |
| Narrowest bar at least 2 px wide | 69 | 58 (84%) | 8 |
| 1.5 to 2 px | 55 | 37 (67%) | 16 |
| Under 1.5 px | 105 | 29 (28%) | 73 |

No wrong value was shown, and nothing was boxed as a barcode in the 20 views without a label. The limit is the width of the bars in the
picture: a label must be close enough. A large label held alone scored below 0.70 in 8 of 20 views, a sheet of labels almost never.

## Stability

`box_stability.json`: clips rendered at 8 frames per second from still photos, without and with state between frames. Mean per clip:

| | Clips | No state | State kept |
|---|---|---|---|
| Hand turning dirty: box changes (drop-outs and returns) | 3 | 9.67 | **2.0** |
| Hand held still: box changes | 3 | 0 | 0 |
| Hand held still: frames with a box | 3 | 67% | 67% |
| People: box changes | 3 | 0 | 0 |
| Clean/dirty flips | 12 | 0 | 0 |
| Dirt on real hands: box changes | 9 | not shown | 2.0 |
| Dirt on real hands: frames with a mark | 9 | not shown | 40% |

A box can stay up to 0.375 s after the object has gone; the safety alert is not delayed. One of the three still hands was never found,
and the change from clean to dirty was recognised in only 1 of 3 clips: both are limits of the detector. Dirt marks are shown from
their second frame on, so nothing is shown without state.

## Speed and reliability

GTX 1650 4 GB laptop, live 1280x720 camera, full Workflow, nearly empty view. `runtime.json`: six sessions, then two minutes with the
server killed half way.

| | |
|---|---|
| Speed (medians) | 7.1 frames per second, 180 ms per frame; 6.1 in the live test with hands and labels in view |
| Start to live detection | 19 to 35 s, depending on whether WSL2 has to start |
| Stop: camera released, GPU memory freed | 0.5 s, 1.1 s |
| Server killed | never shown as live meanwhile; live again after 28 s |
| CPU | app 0.24 cores, server 1.0 cores |
| Memory | app 149 MB, server 2.2 GB, GPU 849 MiB |
| App after six sessions | same threads and handles, memory within 1 MB |

The speed depends on what else the laptop does: an earlier build was measured at 8.8 frames per second one day and at 7.4 the next,
where this one reached 6.5 to 7.3.

`launcher.json`: `Start_OneCam.bat` with Chrome, one run per case. Seconds until each part was gone:

| | Camera | Inference server | App |
|---|---|---|---|
| Last tab closed during detection | 4.5 | 4.5 | 8.7 |
| Browser killed | 6.9 | 6.9 | 10.2 |
| Tab closed while the server was starting | 4.7 | 4.7 | 9.2 |
| App killed | 2.0 | 3.3 | 2.6 |

Refreshing, and closing one of two tabs, left the session running. Afterwards the camera could be opened by another program and the GPU
memory was free. An unrelated WSL2 process named like an Inference server was not affected.

## What was verified, and what needs Roboflow

| Function | Status | Live Roboflow access |
|---|---|---|
| App, launcher, sessions, camera handling | automated tests, `launcher.json`, `runtime.json` | offline |
| Dataset preparation | byte-identical rebuild from the original inputs | offline, except that person labels need the Inference server and an API key |
| Annotation records and manifests | automated tests | offline |
| Dataset upload | mocked API tests, the real client against a local stub, and a dry run over all 4,487 images. **This version of the script has not uploaded to Roboflow** | write access |
| Training | recorded run in `training.json`; not repeated | write access and credits |
| Detection, Workflow and speed figures | measured on the local server | offline |
| Setup from a fresh clone | new clone, new Python environments on Windows and in WSL2, empty caches, no API key: the launcher cases passed, and the server downloaded nothing from Roboflow. Done on the author's laptop, **not yet on a second computer** | offline |

## Before production use

This delivery is a working prototype. It is fit for a supervised trial. Unsupervised use needs at least:

| Requirement | State |
|---|---|
| Site acceptance test passed, with recorded counts | open |
| Model trained with pictures from the site: printed labels, the real kinds of dirt, the lighting, the work clothes | open |
| Hand labels checked by a second person | open |
| Protection of people by certified safety equipment. OneCam may only add information | outside the scope |
| Test on the target computer; so far one laptop | open |
| Continuous run of at least one shift. The longest measured session is 2 minutes | open |
| Login or a kiosk account, if others can use the workstation; the page has no user management | open |
| Notification when OneCam is offline. Today only the page shows it | open |
| Agreement with works council and data protection on filming at the workplace, although no picture is stored | customer |

## Limitations

1. The test sets are small. One photo can move a rate by several points, and no confidence intervals are given.
2. The barcode training images are all synthetic, which explains the low scores on printed labels. Adding photos of real labels is the
   first thing to do in a next training.
3. The decoder can misread. The check character, two agreeing reads and the conflict rule make a wrong value unlikely, not impossible.
4. Small, distant, blurred or glossy labels are not read. Only Code 128 is supported.
5. Many dirty hands and most small dirt marks are missed on ordinary photos, see the tables above.
6. An object that the model scores above the confidence as a hand or person is shown, whatever it is.
7. Some clean-hand test images from the Universe datasets are video frames next to training frames, so those figures are slightly
   optimistic. The reserved photos are not affected.
8. Part of the person ground truth was added by a pretrained RF-DETR model, which favours RF-DETR.
9. The real hand photos, including the reserved ones, were labelled by an AI assistant without an independent human check, so the
   hand figures measure agreement with those labels.
10. Tested with one camera, one laptop and one room.
11. "Dirty" means visible surface dirt, not germs or sanitation compliance.
12. This is a prototype, not a certified safety interlock.
