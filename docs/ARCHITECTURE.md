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

Every request carries `workflows/onecam_unified.json`, so the file in this repository is what runs. A copy is saved in the
Roboflow workspace; `python deploy/sync_workflow.py --check` compares the two.

The model is loaded from `models/onecam-v4`. The start script links `models/` into the server's working directory and allows local
packages, so the model id `models/onecam-v4` needs no API key. This is safe only because the server listens on 127.0.0.1.

## The Workflow

One RF-DETR pass yields all five classes: `person`, `barcode`, `clean_hand`, `dirty_hand` and `dirt_mark`.

| Steps | Purpose |
|---|---|
| `continue_confidence`, `hand_confidence` | thresholds derived from the operator's confidence: 0.4x keeps an existing box alive, 0.6x calls a hand dirty |
| `detector` | RF-DETR |
| `people`, `barcode_boxes`, `hands`, `dirt` | split by class |
| `dirty_hands`, `clean_hands`, `clean_only`, `hands_judged` | a dirty box replaces an overlapping clean box, so a hand has one verdict |
| `tracker`, `people_stable` | ByteTrack and stabilisation for people |
| `hand_tracker`, `hand_class_lock`, `hands_stable` | the same for hands, with a class lock against clean/dirty flicker |
| `people_now_in_zone`, `zone_check`, `zone_status`, `zone_color` | ALERT while a person's feet are in the polygon |
| `barcode_padding`, `barcode_crops`, `decoder` | pad, crop and decode each barcode |
| `people_sure` to `hands_shown`, `viz_*` | choose and draw the boxes |
| `on_alert`, `safety_event` | optional Vision Event with a 10 s cooldown |

Locating and decoding are separate steps. The detector also finds codes that are too small or damaged to read; those are
reported as UNREADABLE. A value is shown only if the decoder returned it from inside that box.

## Native and custom

| Function | Roboflow native | Custom |
|---|---|---|
| Detection, tracking, stabilisation, class lock | yes | |
| Zone check, cropping, decoding, drawing, events | yes | |
| State between frames | engine and blocks | `POST /workflows/run_stateful`. The standard `/workflows/run` builds a new engine for every request, so trackers would forget everything. The route keeps one engine per video session, and replaces it when settings change, after a gap of 1.5 s, or after an error |
| Decoded value above each box | | `app/results.py`; native label blocks cannot label a box with the output of another block |
| Operator verdicts | per frame | `app/smoothing.py`: an alert is raised on the first frame and cleared after 1 s without anyone in the zone. The hand verdict is a majority vote over 1.5 s, in which a dirt mark inside a hand box also counts as dirty |
| Camera, operator page, process lifecycle | | `app/` |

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
- No picture is written to disk, and core dumps of the server are disabled. Pictures leave the machine only if Vision Events are
  enabled (`disable_events: false`).
- The Inference server contacts Roboflow to check the API key, fetch the model and report usage counts. Metrics reporting and
  active-learning uploads are turned off.
- The API key is read from `.env`, which git ignores, and is sent in a header, never in a URL.
