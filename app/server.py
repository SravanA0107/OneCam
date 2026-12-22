"""FastAPI operator server: UI, MJPEG stream, state and control endpoints."""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.camera import CONNECTED, CameraWorker, opencv_factory
from app.config import Config
from app.frames import LatestFrame
from app.inference import ONLINE, InferenceWorker, WorkflowClient, model_ids
from app.zones import load_zones, safety_zone, save_zones, validate_points

log = logging.getLogger("onecam")
STATIC = Path(__file__).parent / "static"


class OneCam:
    """Wires camera, inference and zone state together; independent of HTTP for testing."""

    def __init__(self, cfg: Config, camera: CameraWorker | None = None, client=None,
                 frames: LatestFrame | None = None) -> None:
        self.cfg = cfg
        cam, inf = cfg.camera, cfg.inference
        self.width, self.height = int(cam.get("width", 1280)), int(cam.get("height", 720))
        self.frames = frames or LatestFrame()
        self.zones = load_zones(cfg.zones_file)
        self._zone_lock = threading.Lock()
        self.camera = camera or CameraWorker(
            opencv_factory(int(cam.get("index", 1)), cam.get("backend", "dshow"), self.width, self.height),
            self.frames, self.width, self.height,
            float(cam.get("reconnect_min_s", 0.5)), float(cam.get("reconnect_max_s", 8.0)))
        self.client = client or WorkflowClient(
            cfg.inference_url, cfg.api_key, cfg.workflow_path, float(inf.get("timeout_s", 10.0)),
            int(inf.get("jpeg_quality", 80)), inf.get("video_identifier", "onecam-cam0"))
        if hasattr(self.client, "extra_inputs"):
            self.client.extra_inputs = dict(inf.get("workflow_inputs") or {})
        self.worker = InferenceWorker(
            self.client, self.frames, self.zone_points, float(inf.get("confidence", 0.5)),
            cfg.metrics_window, float(inf.get("retry_min_s", 0.5)), float(inf.get("retry_max_s", 5.0)),
            float(inf.get("max_result_age_s", 2.0)), self.processed_fps)
        self.server_info: dict | None = None
        self._stop = threading.Event()
        self._raw_cache: tuple[int, bytes] | None = None

    def processed_fps(self) -> float:
        """Frame rate the Workflow really sees. The trackers turn it into their memory in seconds, so sending the
        camera's 30 FPS while 8 are analysed would keep lost tracks almost four times too long."""
        return min(self.camera.fps or 8.0, self.worker.fps or 8.0)

    # -- zone ----------------------------------------------------------------------
    def zone_points(self) -> list[list[int]]:
        with self._zone_lock:
            return [list(p) for p in safety_zone(self.zones)["points"]]

    def set_zone(self, points, persist: bool) -> list[list[int]]:
        pts = validate_points(points, self.width, self.height)
        with self._zone_lock:
            safety_zone(self.zones)["points"] = pts
            if persist:
                save_zones(self.cfg.zones_file, self.zones)
        return pts

    # -- lifecycle -------------------------------------------------------------------
    def start(self) -> None:
        self.camera.start()
        self.worker.start()
        threading.Thread(target=self._poll_info, name="info", daemon=True).start()
        if self.cfg.inference.get("autostart", True):
            self.worker.start_inference()

    def stop(self) -> None:
        self._stop.set()
        self.worker.stop()
        self.camera.stop()

    def _poll_info(self) -> None:
        while not self._stop.is_set():
            self.server_info = self.client.info()
            self._stop.wait(float(self.cfg.inference.get("info_poll_s", 5.0)))

    # -- outputs ----------------------------------------------------------------------
    def state(self) -> dict:
        res = self.worker.live_result()
        cam_status = self.camera.status
        if cam_status != CONNECTED:
            res = None  # camera lost: never report the last detections as live (same rule as display_frame)
        info = self.server_info
        inf_status = self.worker.status
        if inf_status == ONLINE and res is None and self.worker.running:
            inf_status = "WAITING"  # online but no fresh result (e.g. camera down)
        s = {
            "camera": {"status": cam_status, "fps": round(self.camera.fps, 1),
                       "resolution": [self.width, self.height]},
            "inference": {
                "status": inf_status, "running": self.worker.running,
                "fps": round(self.worker.fps, 2),
                "latency_ms": None if self.worker.latency_ms is None else round(self.worker.latency_ms, 1),
                "confidence": self.worker.confidence, "error": self.worker.error,
                "frames_processed": self.worker.frames_processed, "frames_skipped": self.worker.frames_skipped,
                "server": {"url": self.cfg.inference_url, "reachable": info is not None,
                           "name": (info or {}).get("name"), "version": (info or {}).get("version")},
                "workflow": Path(self.client.spec_path).name,
                "models": model_ids(self.client.spec, getattr(self.client, "extra_inputs", None)),
            },
            "live": res is not None,
            "zone": {"name": safety_zone(self.zones).get("label", "safety_zone"), "points": self.zone_points()},
            "result_age_ms": None if res is None else round((time.monotonic() - res.captured_ts) * 1000, 1),
        }
        summary = res.summary() if res else {
            "zone_status": "UNKNOWN", "people": 0, "people_in_zone": 0, "tracker_ids": [], "barcodes": [],
            "hands": [], "hand_status": "NONE", "dirt_marks": 0}
        s.update(summary)
        return s

    def _placeholder(self, text: str) -> bytes:
        img = np.full((self.height, self.width, 3), 28, np.uint8)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        cv2.putText(img, text, ((self.width - tw) // 2, (self.height + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (200, 200, 200), 2, cv2.LINE_AA)
        return cv2.imencode(".jpg", img)[1].tobytes()

    def display_frame(self) -> tuple[str, bytes]:
        """('annotated'|'raw'|'nosignal', jpeg). Annotated only when the result is live."""
        res = self.worker.live_result()
        if res is not None and res.annotated_jpeg and self.camera.status == CONNECTED:
            return f"a{res.seq}", res.annotated_jpeg
        f = self.frames.latest()
        if f is None or self.camera.status != CONNECTED:
            return "nosignal", self._placeholder("NO CAMERA SIGNAL")
        if self._raw_cache is None or self._raw_cache[0] != f.seq:
            self._raw_cache = (f.seq, cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        return f"r{f.seq}", self._raw_cache[1]


def create_app(cfg: Config, onecam: OneCam | None = None, autostart: bool = True) -> FastAPI:
    oc = onecam or OneCam(cfg)

    @asynccontextmanager
    async def lifespan(_app):
        if autostart:
            oc.start()
        yield
        oc.stop()

    app = FastAPI(title="OneCam", lifespan=lifespan)
    app.state.onecam = oc
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"ok": True, "camera": oc.camera.status, "inference": oc.worker.status}

    @app.get("/api/state")
    def state():
        return JSONResponse(oc.state())

    @app.post("/api/control")
    def control(cmd: dict = Body(...)):
        action = cmd.get("action")
        if action == "start":
            oc.worker.start_inference()
        elif action == "stop":
            oc.worker.stop_inference()
        elif action == "confidence":
            try:
                v = float(cmd.get("value", 0.5))
            except (TypeError, ValueError) as e:
                raise HTTPException(400, "confidence must be a number") from e
            if not 0.05 <= v <= 0.95:
                raise HTTPException(400, "confidence must be within 0.05..0.95")
            oc.worker.confidence = v
        elif action == "zone":
            try:
                oc.set_zone(cmd.get("points", []), persist=bool(cmd.get("save", True)))
            except (ValueError, TypeError) as e:
                raise HTTPException(400, str(e)) from e
        else:
            raise HTTPException(400, f"unknown action {action!r}")
        return oc.state()

    @app.get("/stream.mjpg")
    def stream():
        def gen():
            last = None
            while True:
                key, jpg = oc.display_frame()
                if key != last or key == "nosignal":
                    last = key
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                time.sleep(0.5 if key == "nosignal" else 0.03)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    return app
