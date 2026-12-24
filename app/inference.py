"""Workflow client and the latest-frame inference loop."""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

from app.frames import Frame, LatestFrame
from app.results import Result, overlay_barcodes, parse_outputs
from app.smoothing import BarcodeTracker, VerdictSmoother

log = logging.getLogger("onecam.inference")

STOPPED, STARTING, ONLINE, OFFLINE = "STOPPED", "STARTING", "ONLINE", "OFFLINE"


def model_ids(spec: dict, inputs: dict | None = None) -> list[str]:
    """Model ids used by the Workflow; `$inputs.x` references resolve to the sent value or the input default."""
    defaults = {i["name"]: i.get("default_value") for i in spec.get("inputs", [])}
    out = []
    for step in spec.get("steps", []):
        mid = step.get("model_id")
        if isinstance(mid, str) and mid.startswith("$inputs."):
            name = mid.split(".", 1)[1]
            mid = (inputs or {}).get(name, defaults.get(name))
        if isinstance(mid, str):
            out.append(mid)
    return out


class WorkflowClient:
    def __init__(self, url: str, api_key: str, spec_path: Path, timeout: float = 10.0,
                 jpeg_quality: int = 80, video_identifier: str = "onecam-cam0",
                 endpoint: str = "/workflows/run_stateful", scene_cut: float = 45.0) -> None:
        self.url, self.endpoint, self.scene_cut = url.rstrip("/"), endpoint, scene_cut
        self.spec_path = Path(spec_path)
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.timeout, self.jpeg_quality, self.video_identifier = timeout, jpeg_quality, video_identifier
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.frame_number = 0
        self.session_number = 0
        self._last_thumb: np.ndarray | None = None
        self.warm = False  # the first request after a start or an outage also loads the model
        self.extra_inputs: dict = {}  # static Workflow inputs from configs/app.yaml (inference.workflow_inputs)

    def new_session(self) -> None:
        """Forget server-side tracks: trackers, stabilisers and class locks are kept per video_identifier."""
        self.session_number += 1
        self._last_thumb = None

    def _check_scene(self, image: np.ndarray) -> None:
        """Start a new session on a scene cut, so no box is carried into another view."""
        thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
        thumb = thumb.astype(np.float32) - thumb.mean()  # ignore overall brightness changes
        if self._last_thumb is not None and float(np.abs(thumb - self._last_thumb).mean()) > self.scene_cut:
            self.new_session()
        self._last_thumb = thumb

    def run(self, frame: Frame, zone: list[list[int]], confidence: float, fps: float) -> Any:
        ok, buf = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        self.frame_number += 1
        self._check_scene(frame.image)
        image = {"type": "base64", "value": base64.b64encode(buf.tobytes()).decode("ascii"),
                 "video_metadata": {"video_identifier": f"{self.video_identifier}-{self.session_number}",
                                    "frame_number": self.frame_number, "fps": round(fps or 10.0, 2),
                                    "frame_timestamp": dt.datetime.fromtimestamp(frame.wall_ts).isoformat(),
                                    "comes_from_video_file": False}}
        body = {"specification": self.spec,
                "inputs": {**self.extra_inputs, "image": image, "zone": zone, "confidence": float(confidence)}}
        timeout = self.timeout if self.warm else max(self.timeout, 90.0)
        self.warm = False
        r = self.session.post(f"{self.url}{self.endpoint}", json=body, timeout=(5.0, timeout))
        if r.status_code != 200:
            raise RuntimeError(f"workflow HTTP {r.status_code}: {r.text[:300]}")
        self.warm = True
        return r.json().get("outputs")

    def close(self) -> None:
        """End of a session: forget the tracks and the last picture, and close the connections."""
        self.new_session()
        self.warm = False
        self.session.close()

    def info(self) -> dict | None:
        try:
            r = self.session.get(f"{self.url}/info", timeout=2)
            return r.json() if r.ok else None
        except (requests.RequestException, ValueError):
            return None


class InferenceWorker:
    def __init__(self, client, frames: LatestFrame, get_zone: Callable[[], list], confidence: float = 0.5,
                 window: int = 30, retry_min: float = 0.5, retry_max: float = 5.0,
                 max_result_age: float = 2.0, get_fps: Callable[[], float] = lambda: 10.0,
                 sleep: Callable[[float], None] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.client, self.frames, self.get_zone, self.get_fps = client, frames, get_zone, get_fps
        self.confidence = confidence
        self.retry_min, self.retry_max, self.max_result_age = retry_min, retry_max, max_result_age
        self.backoff = retry_min
        self.status = STOPPED
        self.running = False
        self.error: str | None = None
        self.last_seq = 0
        self.frames_processed = 0
        self.frames_skipped = 0
        self._result: Result | None = None
        self.smoother, self.barcodes = VerdictSmoother(), BarcodeTracker()
        self._lock = threading.RLock()  # also makes stopping and storing a finished frame exclude each other
        self._latencies: deque[float] = deque(maxlen=window)
        self._done_ts: deque[float] = deque(maxlen=window)
        self._clock = clock
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._halt = threading.Event()  # set while stopped; interrupts the retry back-off
        self._sleep = sleep or self._halt.wait
        self._run_id = 0
        self._discarded = 0
        self._thread: threading.Thread | None = None

    # -- control -------------------------------------------------------------------
    def start_inference(self) -> None:
        if not self.running:
            self._run_id += 1
            self.status, self.error, self.backoff = STARTING, None, self.retry_min
            self._latencies.clear()
            self._done_ts.clear()
        self._halt.clear()
        self.running = True
        self._wake.set()

    def stop_inference(self) -> None:
        with self._lock:
            self.running = False
            self._halt.set()
            self.status, self.error = STOPPED, None
            self._set_result(None)

    def discard_results(self) -> None:
        """Forget the current result, the alert hold and the frame in flight. Call after changing the zone."""
        with self._lock:
            self._discarded += 1
            self._set_result(None)

    def _set_result(self, r: Result | None) -> None:
        with self._lock:
            # A gap in results (e.g. camera lost) is not bridged.
            if r is None or self._result is not None and r.received_ts - self._result.received_ts > self.max_result_age:
                self.smoother.reset()
                self.barcodes.reset()
            if r is not None:
                r.smoothed = self.smoother.update(r.received_ts, r.zone_status, r.hand_status)
                r.barcodes = self.barcodes.update(r.received_ts, r.barcodes)
                r.annotated_jpeg = overlay_barcodes(r.annotated_jpeg, r.barcodes)
            self._result = r

    # -- one iteration (unit-testable) ----------------------------------------------
    def step(self, wait: float = 0.5) -> bool:
        if not self.running:
            self._set_result(None)
            return False
        frame = self.frames.wait_newer(self.last_seq, wait)
        if frame is None:
            return False
        if self.last_seq and frame.seq > self.last_seq + 1:
            self.frames_skipped += frame.seq - self.last_seq - 1
        self.last_seq, run_id, discarded = frame.seq, self._run_id, self._discarded  # before the zone is read
        try:
            outputs = self.client.run(frame, self.get_zone(), self.confidence, self.get_fps())
            now = self._clock()
            result = parse_outputs(outputs, frame.seq, now)  # a malformed response is a failure too
            result.captured_ts = frame.ts
        except Exception as e:  # noqa: BLE001 - any failure means the result is not live
            with self._lock:
                if not self.running or run_id != self._run_id:
                    return False  # stopped meanwhile; the server may have been shut down on purpose
                self._set_result(None)
                getattr(self.client, "new_session", lambda: None)()  # nothing is carried over an outage
                if self.status != OFFLINE:
                    log.warning("inference offline: %s", e)
                self.status = OFFLINE
                self.error = str(e)[:300]
            self._sleep(self.backoff)
            self.backoff = min(self.backoff * 2, self.retry_max)
            return False
        with self._lock:
            if not self.running or run_id != self._run_id:  # stopped while the request was in flight
                return False
            if discarded == self._discarded:  # else the zone changed while the request was in flight
                self._set_result(result)
            self._latencies.append(now - frame.ts)
            self._done_ts.append(now)
            self.frames_processed += 1
            self.status, self.error, self.backoff = ONLINE, None, self.retry_min
            return True

    # -- read side -------------------------------------------------------------------
    def live_result(self) -> Result | None:
        """The current result only if inference is online and the result is fresh."""
        with self._lock:
            r = self._result
        if r is None or self.status != ONLINE or not self.running:
            return None
        if self._clock() - r.captured_ts > self.max_result_age:  # age of the picture, not of the response
            return None
        return r

    @property
    def fps(self) -> float:
        t = list(self._done_ts)
        if len(t) < 2 or self._clock() - t[-1] > self.max_result_age:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 0.0

    @property
    def latency_ms(self) -> float | None:
        if not self._latencies or self.fps == 0.0:
            return None
        return statistics.median(self._latencies) * 1000.0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="inference", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self.running:
                self._wake.wait()  # idle costs nothing
                self._wake.clear()
                continue
            try:
                self.step()
            except Exception:
                log.exception("inference loop error")
                self._sleep(1.0)

    def stop(self) -> None:
        self._stop.set()
        self._halt.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3)
