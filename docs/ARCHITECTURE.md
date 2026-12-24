# Architecture

```mermaid
flowchart LR
  CAM[USB camera<br/>1280x720] --> CT[camera thread]
  CT --> LF[(newest frame)]
  LF --> IT[inference thread]
  IT -- "Workflow definition, image,<br/>zone, confidence" --> INF
  subgraph WSL2 [WSL2, GPU]
    INF[Roboflow Inference 1.11<br/>127.0.0.1:9001]
  end
  INF -- "annotated image, detections,<br/>decoded values, zone status" --> IT
  IT --> API[FastAPI<br/>127.0.0.1:8600]
  LF -. "raw picture while inference is offline" .-> API
  API --> UI[operator page]
  INF -. "safety_alert, off by default" .-> VE[(Roboflow Vision Events)]
```

## Components

| Component | Responsibility |
|---|---|
| `Start_OneCam.bat`, `app/launch.py` | start the app unless it is running, and open the page |
| `app/camera.py`, `app/frames.py` | own the camera, reconnect after errors, keep only the newest frame |
| `app/inference.py` | send the newest frame to the Workflow, retry after failures, start a new tracking session when the scene changes |
| `app/results.py`, `app/smoothing.py` | turn the Workflow output into the state shown to the operator |
| `app/server.py`, `app/static/` | sessions, page, live view, controls, zone editor |
| `app/edge.py` | start the Inference server with a session and stop it afterwards |
| `deploy/edge/` | the Inference server, with one additional route |

Every request carries `workflows/onecam_unified.json`, so the file in this repository is what runs. With workspace access,
`python deploy/sync_workflow.py` saves it on Roboflow for viewing and editing, and `--check` compares the two.
A run on Roboflow uses the same steps but differs in two points that live in `deploy/edge/`: single requests keep no tracks between
frames, and the decoder also reads symbologies other than Code 128.

The model is loaded from `models/onecam-v4`. The start script links `models/` into the server's working directory and allows local
packages, so the model id `models/onecam-v4` needs no API key. This is safe only because the server listens on 127.0.0.1.

## The Workflow

`workflows/onecam_unified.json`, 56 steps, all native blocks. One RF-DETR pass yields all five classes: `person`, `barcode`,
`clean_hand`, `dirty_hand` and `dirt_mark`.

| Roboflow block | Used for |
|---|---|
| Object Detection Model | RF-DETR Medium |
| Per-Class Confidence Filter, Detections Filter, Expression | thresholds per class |
| ByteTrack Tracker, Stabilize Detections, Track Class Lock | steady people, hands and dirt marks |
| Detections Consensus, Detections Difference, Overlap Filter | one verdict per hand, dirt that lies on a dirty hand |
| Time in Zone | safety zone |
| Detection Offset, Dynamic Crop, Barcode Detection | barcode reading |
| Polygon Zone, Bounding Box and Label Visualization | drawing |
| Continue If, Roboflow Vision Events | optional safety events |

### Confidence per class

The classes score differently, so one threshold does not fit all. Correct dirt marks have a median score of 0.30 on the validation
photos, and printed barcodes scored mostly below 0.5 in the live session, although their boxes were right.

| Class | Appears at | Stays visible at | Why |
|---|---|---|---|
| person | slider | 0.4 x slider | |
| hand | slider | 0.4 x slider, for a hand already shown | a weak hand must not appear by itself |
| hand is dirty | 0.6 x slider, on a hand that reaches the slider | 3 frames of the other class switch it | chosen on the validation split |
| dirt mark on a dirty hand | 0.7 x slider | 0.5 x slider | chosen on the validation split |
| dirt mark elsewhere | slider | 0.5 x slider | it can turn a hand dirty |
| barcode | 0.05, not tied to the slider | | the decoder checks it |

### Who is in the zone

A person is in the zone when the bottom centre of the box, normally the feet, is inside. If the box reaches the lower border of the
picture (y of 700 or more), the feet cannot be seen, and the middle of the box counts as well. Otherwise somebody standing close to
the camera, inside a zone that ends above the border, would raise no alert.

The operator can remove the zone. `configs/zones.yaml` then holds `zones: []`, and the app sends an empty polygon. `watched_area`
replaces it with the whole picture, so every person in view raises the alert. No zone is drawn.

After every change of the zone, the app drops the current result, the one second alert hold and the frame that is still being
processed, so the old zone cannot cause or show an alert any more. The server starts new tracks, because the inputs changed.

### Steps

| Steps | Purpose |
|---|---|
| `continue_confidence`, `hand_confidence`, `mark_confidence`, `mark_continue_confidence` | thresholds derived from the operator's confidence: 0.4x keeps an existing box alive, 0.6x calls a hand dirty, a dirt mark on a dirty hand appears at 0.7x and stays at 0.5x |
| `detector`, `class_confidence` | RF-DETR, then a confidence filter per class. Barcodes pass from 0.05 whatever the slider says, because the decoder checks them |
| `people`, `barcode_boxes`, `hands`, `dirt_candidates` | split by class |
| `dirty_hands`, `clean_hands`, `clean_only`, `hands_certain` to `hands_judged` | a dirty box replaces an overlapping clean box, so a hand has one verdict. The dirty score may be as low as 0.6x, but the hand itself, clean or dirty, must reach the operator's confidence |
| `tracker`, `people_stable` | ByteTrack and stabilisation for people |
| `hand_tracker`, `hand_class_lock`, `hands_locked`, `hands_stable` | the same for hands, with a class lock against clean/dirty flicker. Only a box at the operator's confidence starts a hand; weaker ones keep it alive, and a hand lost for 5 frames has to start again |
| `watched_area`, `people_now_in_zone`, `zone_check`, `people_cut_off`, `zone_check_cut_off`, `zone_status`, `zone_color` | ALERT while a person is in the zone, otherwise CLEAR |
| `dirt_on_dirty_hands`, `dirt_sure`, `dirt_found` | weaker marks count only on a hand already judged dirty; elsewhere a mark needs the full confidence. Only `dirt_sure` can turn a hand dirty |
| `dirt_tracker`, `dirt` | ByteTrack and stabilisation for dirt marks |
| `barcode_padding`, `barcode_crops`, `decoder` | pad, crop and decode each barcode |
| `frame_decoder` | the same decoder on the whole frame, for labels that the detector missed |
| `people_sure` to `hands_shown`, `viz_*` | choose and draw the boxes |
| `on_alert`, `safety_event` | optional Vision Event with a 10 s cooldown |

Locating and decoding are separate steps. The decoder reads Code 128 only: its check character is verified, whereas symbologies
without one can turn stripes into a value (`deploy/edge/code128.py`). A misread can still pass the check: a printed `PALLET-00251` was
also returned as `PALLET-z."P` in 3 frames. So a frame with two values for one label does not count, and the app shows a value only
when two of the last three reads of that label within 1.5 s agree. A code that cannot be read is reported as UNREADABLE if the detector was sure of it (0.7) in three frames.
Weaker boxes without a value are not shown.

## Native and custom

| Function | Roboflow native | Custom |
|---|---|---|
| Detection, tracking, stabilisation, class lock | yes | |
| Zone check, cropping, events, drawing of the zone, people, hands and dirt | yes | |
| State between frames | engine and blocks | `POST /workflows/run_stateful`. The standard `/workflows/run` builds a new engine for every request, so trackers would forget everything. The route keeps one engine per video session, and replaces it when settings change, after a gap of 1.5 s, or after an error |
| Barcode boxes and values | crop, decode | `app/smoothing.py` decides which are shown, `app/results.py` draws them; native blocks cannot do either from the output of the decoder over several frames |
| Barcode decoding | Barcode Detection block | `deploy/edge/code128.py` limits it to Code 128 and adds a second try on an enlarged, sharpened crop |
| Operator verdicts | per frame | `app/smoothing.py`: an alert is raised on the first frame and cleared after 1 s without anyone in the zone. The hand verdict is a majority vote over 1.5 s, in which a dirt mark inside a hand box also counts as dirty |
| Camera, operator page, process lifecycle | | `app/` |

## Engineering decisions

| Decision | Reason | Consequence |
|---|---|---|
| One model for all three inspections | one pass per frame on a 4 GB GPU, one artefact to version | a retraining for one class can move the others, so every class is tested again |
| RF-DETR Medium at 576x576 | fits the frame budget; small objects need the capacity | not compared with the Small version on this data |
| Processing on the workstation | no picture leaves the site, no dependency on a network | the site needs a GPU |
| Model in the repository instead of a download with a key | runs offline, no secret on the workstation, the version is fixed by Git | 128 MB in Git LFS; a new model is a commit |
| Workflow sent with every request | the reviewed file is what runs; no hidden state on a server | a change on Roboflow has no effect until it is committed |
| Newest frame only, no queue | the display and the alert are never behind | frames are skipped: 6 to 9 per second are analysed |
| Low barcode threshold with a decoder behind it | the detector is unsure of printed labels, the decoder is not | one crop is decoded for every weak candidate |
| Code 128 only | false reads from symbologies without a check character | other codes need a change in `code128.py` and new tests |
| Own HTTP route for tracker state | the standard route forgets it. `InferencePipeline` keeps it, but would move the camera into WSL2, which has no direct access to USB cameras | one custom file to check after an update of `inference` |

## Sessions and shutdown

Nothing runs until the operator presses Start. A session then owns the camera thread, the inference loop and the Inference
server. It ends on Stop, or when no page has reported for 8 s (3 s after a page says that it is closing, which leaves time for a
refresh). The app exits 5 s after the last page is gone, or after a minute if no page ever opened.

- Pages report from a Web Worker, because browsers slow down the timers of hidden tabs.
- The thread that opened the camera always releases it, also if Stop arrives while it is still opening.
- The server process is ended rather than only unloading the model, because an idle CUDA process keeps GPU memory.
- The app owns the server through a pipe: `start_edge_server.sh --owned` runs until its stdin closes, which also happens when the
  app is killed. No process is searched by name, so other programs in WSL2 are not affected.

The times are set under `session` in `configs/app.yaml`.

## Failure behaviour

Stale results are never shown as live.

- An inference error clears the result at once. The page shows the raw picture with INFERENCE OFFLINE, and the app retries or
  restarts the server.
- A result from a picture older than 2 s is not live.
- A camera error clears the view, the detections and the zone status. A driver that blocks counts as disconnected after 3 s.
- A sudden change of scene starts a new tracking session, so no box is carried into another view.

## Security and privacy

- Both servers listen on loopback only. The app accepts requests only from its own page, so other websites cannot start the camera
  or read the picture.
- Custom Python blocks are switched off in the Inference server, so a local program that reaches port 9001 cannot run code in it.
- No picture is written to disk, and core dumps of the server are disabled. Pictures leave the machine only if Vision Events are
  enabled (`disable_events: false`).
- No API key is needed: the bundled model is loaded from disk, and the Workflow also runs without a network connection. With a
  Roboflow model id and a key, the server checks the key, downloads the model and reports usage counts. Metrics reporting and
  active-learning uploads are turned off.
- An optional API key is read from `.env`, which git ignores, and is sent in a header, never in a URL.
