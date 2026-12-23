# Architecture

```mermaid
flowchart LR
  CAM[USB camera<br/>1280x720] --> CT[camera thread<br/>reconnects by itself]
  CT --> LF[(latest frame)]
  LF --> IT[inference thread<br/>newest frame only]
  IT -- "Workflow specification, image,<br/>zone, confidence" --> INF
  subgraph WSL2 [WSL2, GPU]
    INF[Roboflow Inference 1.11<br/>127.0.0.1:9001]
  end
  INF -- "annotated image, detections,<br/>decoded values, zone status" --> IT
  IT --> API[FastAPI :8600]
  LF -. "raw feed when inference is offline" .-> API
  API --> UI[operator page]
  INF -. "safety_alert, off by default" .-> VE[(Roboflow Vision Events)]
```

The app sends `workflows/onecam_unified.json` with every request, so the file in this repository is the source of truth.
The same Workflow is saved in the Roboflow workspace; `scripts/sync_workflow.py --check` compares the two.

## The Workflow

One RF-DETR pass produces all five classes; everything after it is native Roboflow blocks.

| Steps | Purpose |
|---|---|
| `continue_confidence`, `hand_confidence` | two thresholds derived from the operator's confidence: 0.4x keeps an existing box alive, 0.6x calls a hand dirty |
| `detector` | the RF-DETR model |
| `people`, `barcode_boxes`, `hands`, `dirt` | split the detections by class |
| `dirty_hands`, `clean_hands`, `clean_only`, `hands_judged` | a dirty box replaces an overlapping clean box, so each hand has one verdict |
| `tracker`, `people_stable` | ByteTrack and stabilisation for people |
| `hand_tracker`, `hand_class_lock`, `hands_stable` | the same for hands, plus a class lock against clean/dirty flicker |
| `people_now_in_zone`, `zone_check`, `zone_status`, `zone_color` | ALERT while a person's feet are in the polygon |
| `barcode_padding`, `barcode_crops`, `decoder` | pad, crop and decode each barcode |
| `people_sure` to `hands_shown`, `viz_*` | choose and draw the boxes |
| `on_alert`, `safety_event` | optional Vision Event, 10 s cooldown |

**Localisation and decoding are separate on purpose.** The detector also finds codes that are too small or damaged to
read. Those are shown as UNREADABLE; a value appears only when the decoder returned it.

## Custom code, and why it exists

| Piece | Reason |
|---|---|
| `deploy/edge/`: `POST /workflows/run_stateful` | `/workflows/run` builds a new engine for every request, so trackers forget everything between frames. This route keeps one engine per video session and starts a fresh one when settings change, after a gap of 1.5 s, or after an error |
| `app/camera.py`, `app/frames.py`, `app/inference.py` | a USB camera on Windows with reconnect, and a newest-frame-only loop so delay never builds up |
| `app/results.py` | writes each decoded value above its box, only if it was read inside that box; native label blocks cannot label a box with another block's output |
| `app/smoothing.py` | the alert is raised on the first frame and cleared after 1 s without anyone in the zone; the hand verdict is a 1.5 s majority vote, where a dirt mark inside a hand box also counts as dirty |
| `app/server.py`, `app/static/` | the operator page: start, stop, live view, status, confidence, zone editor |
| `app/edge.py` | starts the Inference server with a session and stops it afterwards |

## Session lifecycle

The app is idle until the page sends an explicit start. A session then owns three things: the camera thread, the inference
loop and the Inference server process. It ends on Stop, or when no page has sent a heartbeat for 8 s (3 s after a page says
that it is closing, which leaves time for a reload).

- The heartbeat runs in a Web Worker, because browsers slow down the timers of hidden pages.
- The camera is always released by the thread that opened it, also if Stop arrives while it is still opening.
- The server process is stopped rather than only unloading the model, because an idle CUDA process keeps GPU memory.
- The app owns the Inference server through a pipe: `start_edge_server.sh --owned` runs until its stdin closes. Windows closes
  the pipe when the app ends in any way, so a killed app leaves no server behind, and no process is searched by name.
- 5 s after the last page is gone the app exits. It counts checks instead of clock time, so a laptop that wakes from sleep
  does not lose its open page. The launcher (`app/launch.py`) announces a page first; an app that is already closing refuses,
  and the launcher then starts a new one.

`tests/test_lifecycle.py` covers this with fakes and `tests/test_launch.py` with real app processes.
`evaluation/launcher_test.py` runs the launcher with a real browser, camera, GPU and WSL2.

## Failure behaviour

Stale results are never shown as live. The rules are tested in `tests/test_app.py` and `tests/test_sessions.py`.

- An inference error clears the result at once. The page shows the raw feed with INFERENCE OFFLINE, and the app retries. If
  the server process has ended, the app starts it again.
- A result from a picture older than 2 s is not shown as live.
- A camera error clears the view, the detections and the zone status, then the app reconnects. If the driver blocks
  instead of failing, the camera is shown as disconnected after 3 s, until the driver responds again.
- A sudden change of scene starts a new tracking session, so no box is carried into another view.
