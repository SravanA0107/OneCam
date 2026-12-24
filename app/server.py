"""FastAPI operator server: UI, MJPEG stream, state and control endpoints.

The camera and the Inference server run only during a session. A session needs an explicit start from an open page and
ends on Stop, or when no page has sent a heartbeat for `session.page_timeout_s`. Soon after the last page is gone the
whole app exits.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.camera import CONNECTED, CameraWorker, opencv_factory
from app.config import Config
from app.edge import LOCAL, make_server
from app.frames import LatestFrame
from app.inference import ONLINE, STARTING, InferenceWorker, WorkflowClient, model_ids
from app.zones import DEFAULT_ZONE, load_zones, safety_zone, save_zones, validate_points

log = logging.getLogger("onecam")
STATIC = Path(__file__).parent / "static"


class OneCam:
    """Wires camera, inference and zone state together; independent of HTTP for testing."""

    def __init__(self, cfg: Config, camera: CameraWorker | None = None, client=None,
                 frames: LatestFrame | None = None, server=None, clock=time.monotonic) -> None:
        self.cfg = cfg
        cam, inf = cfg.camera, cfg.inference
        self.width, self.height = int(cam.get("width", 1280)), int(cam.get("height", 720))
        self.frames = frames or LatestFrame()
        self.zones = load_zones(cfg.zones_file)
        self._zone_lock = threading.Lock()
        self.camera = camera or CameraWorker(
            opencv_factory(int(cam.get("index", 1)), cam.get("backend", "dshow"), self.width, self.height,
                           float(cam.get("fps", 0))),
            self.frames, self.width, self.height,
            float(cam.get("reconnect_min_s", 0.5)), float(cam.get("reconnect_max_s", 8.0)))
        self.client = client or WorkflowClient(
            cfg.inference_url, cfg.api_key, cfg.workflow_path, float(inf.get("timeout_s", 10.0)),
            int(inf.get("jpeg_quality", 80)), inf.get("video_identifier", "onecam-cam0"))
        if hasattr(self.client, "extra_inputs"):
            self.client.extra_inputs = dict(inf.get("workflow_inputs") or {})
        self.worker = InferenceWorker(
            self.client, self.frames, self.zone_points, float(inf.get("confidence", 0.7)),
            cfg.metrics_window, float(inf.get("retry_min_s", 0.5)), float(inf.get("retry_max_s", 5.0)),
            float(inf.get("max_result_age_s", 2.0)), self.processed_fps)
        self.server = server or make_server(cfg.inference_url, bool(inf.get("manage_server", True)))
        self.server_info: dict | None = None
        self.page_timeout = float(cfg.session.get("page_timeout_s", 8.0))
        self.leave_grace = float(cfg.session.get("leave_grace_s", 3.0))
        self.active = False
        self.stop_reason: str | None = None
        self.server_error: str | None = None
        self._clock = clock
        self._pages: dict[str, float] = {}  # page id -> time by which its next heartbeat must arrive
        self._pages_lock = threading.Lock()
        self._expected_until = 0.0
        self.expect_page()
        self._life = threading.Lock()  # one start or stop at a time
        self._end = threading.Event()  # ends the threads of the current session
        self._raw_cache: tuple[int, bytes] | None = None

    def processed_fps(self) -> float:
        """Frame rate the Workflow really sees. The trackers turn it into their memory in seconds, so sending the
        camera's 30 FPS while 8 are analysed would keep lost tracks almost four times too long."""
        return min(self.camera.fps or 8.0, self.worker.fps or 8.0)

    # -- zone ----------------------------------------------------------------------
    def zone_points(self) -> list[list[int]]:
        """The polygon; empty when there is no zone and the whole picture is watched."""
        return (self.zone() or {"points": []})["points"]

    def zone(self) -> dict | None:
        with self._zone_lock:
            z = safety_zone(self.zones)
            return z and {"name": z.get("label", z["name"]), "points": [list(p) for p in z["points"]]}

    def set_zone(self, points, persist: bool) -> list[list[int]]:
        pts = validate_points(points, self.width, self.height)
        with self._zone_lock:
            self._store_zones([{**(safety_zone(self.zones) or DEFAULT_ZONE), "points": pts}], persist)
        return pts

    def remove_zone(self, persist: bool = True) -> None:
        """No zone: the Workflow then watches the whole picture, until one is drawn again."""
        with self._zone_lock:
            self._store_zones([], persist)

    def _store_zones(self, zones: list[dict], persist: bool) -> None:
        data = {**self.zones, "zones": zones}
        if persist:
            save_zones(self.cfg.zones_file, data)  # first: if this fails, nothing has changed
        self.zones = data
        self.worker.discard_results()  # they were judged against the old zone

    # -- pages -------------------------------------------------------------------------
    def expect_page(self) -> None:
        """The launcher is about to open a page: do not exit before the browser had time to load it."""
        self._expected_until = self._clock() + float(self.cfg.session.get("first_page_s", 60.0))

    def heartbeat(self, page: str) -> None:
        now = self._clock()
        with self._pages_lock:
            self._pages[page] = now + self.page_timeout
        self._expected_until = 0.0

    def leave(self, page: str) -> None:
        """The page is closing or reloading. A reload sends the next heartbeat within the grace time."""
        with self._pages_lock:
            if page in self._pages:
                self._pages[page] = min(self._pages[page], self._clock() + self.leave_grace)

    def watched(self) -> bool:
        now = self._clock()
        with self._pages_lock:
            self._pages = {p: t for p, t in self._pages.items() if t > now}
            return bool(self._pages)

    def unused(self) -> bool:
        return not self.active and not self.watched() and self._clock() >= self._expected_until

    # -- session -----------------------------------------------------------------------
    def start_session(self, page: str) -> None:
        self.heartbeat(page)
        with self._life:
            if self.active:
                return
            self.camera.start()
            self._end = threading.Event()
            self.active, self.stop_reason, self.server_error = True, None, None
            for target in (self._watch_pages, self._run_server):
                threading.Thread(target=target, args=(self._end,), name=target.__name__, daemon=True).start()

    def stop_session(self, reason: str, only: threading.Event | None = None) -> None:
        """Camera off first, then free the GPU by stopping the Inference server."""
        with self._life:
            if not self.active or (only is not None and only is not self._end):
                return
            self._end.set()
            self.active, self.stop_reason = False, reason
            self.worker.stop_inference()
            if not self.camera.stop():
                log.warning("camera driver has not returned yet; it is released as soon as it does")
            self._raw_cache = self.server_info = None
            getattr(self.client, "close", lambda: None)()

    def _watch_pages(self, end: threading.Event) -> None:
        while not end.wait(0.5):
            if not self.watched():
                self.stop_session("page closed", only=end)

    def _run_server(self, end: threading.Event) -> None:
        """Bring the Inference server up, start it again if it dies, and stop it with the session."""
        poll, retry = float(self.cfg.inference.get("info_poll_s", 5.0)), 1.0
        try:
            while not end.is_set():
                info = self.client.info()
                if end.is_set():
                    break
                self.server_info = info
                if info is not None:
                    self.server_error, retry = None, 1.0
                    self.worker.start_inference()
                elif self.worker.status != ONLINE:  # a busy server may miss one /info while it still answers frames
                    try:
                        self.server.ensure()
                    except Exception as e:  # noqa: BLE001
                        log.warning("Inference server: %s", e)
                        self.server_error, retry = str(e), min(retry * 2, 30.0)
                end.wait(poll if info is not None else retry)
        finally:
            self.server.stop()

    def start(self) -> None:
        """Start the idle app: no camera, no Inference server."""
        self.worker.start()

    def stop(self) -> None:
        self.stop_session("app stopped")
        self.worker.stop()
        self.server.stop()  # waits for a stop that is already running

    # -- outputs ----------------------------------------------------------------------
    def state(self) -> dict:
        zone = self.zone()  # before the result: a result judged against an older zone is gone by then
        res = self.worker.live_result()
        cam_status = self.camera.status
        if cam_status != CONNECTED:
            res = None  # camera lost: never report the last detections as live (same rule as display_frame)
        info = self.server_info
        inf_status = self.worker.status
        if self.active and not self.worker.running:
            inf_status = STARTING  # waiting for the Inference server
        if inf_status == ONLINE and res is None and self.worker.running:
            inf_status = "WAITING"  # online but no fresh result (e.g. camera down)
        s = {
            "session": {"active": self.active, "stop_reason": self.stop_reason,
                        "camera_released": not self.camera.open},
            "camera": {"status": cam_status, "fps": round(self.camera.fps, 1),
                       "resolution": [self.width, self.height]},
            "inference": {
                "status": inf_status, "running": self.worker.running,
                "fps": round(self.worker.fps, 2),
                "latency_ms": None if self.worker.latency_ms is None else round(self.worker.latency_ms, 1),
                "confidence": self.worker.confidence, "error": self.server_error or self.worker.error,
                "frames_processed": self.worker.frames_processed, "frames_skipped": self.worker.frames_skipped,
                "server": {"url": self.cfg.inference_url, "reachable": info is not None,
                           "name": (info or {}).get("name"), "version": (info or {}).get("version")},
                "workflow": Path(self.client.spec_path).name,
                "models": model_ids(self.client.spec, getattr(self.client, "extra_inputs", None)),
            },
            "live": res is not None,
            "zone": zone,  # None: no zone, the whole picture is watched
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


def create_app(cfg: Config, onecam: OneCam | None = None, on_unused=None) -> FastAPI:
    """`on_unused` is called once when no page has been open for `session.exit_after_s`; __main__ then exits."""
    oc = onecam or OneCam(cfg)
    exit_after, closing = float(cfg.session.get("exit_after_s", 5.0)), False

    async def exit_when_unused():
        """Counts checks, not clock time: after the laptop slept, open pages get the time to report again."""
        nonlocal closing
        checks = 0
        while checks < 10:
            await asyncio.sleep(exit_after / 10)
            checks = checks + 1 if oc.unused() else 0
        closing = True
        on_unused()

    @asynccontextmanager
    async def lifespan(_app):
        oc.start()
        unused = asyncio.create_task(exit_when_unused()) if on_unused else None
        yield
        if unused:
            unused.cancel()
        await run_in_threadpool(oc.stop)

    app = FastAPI(title="OneCam", lifespan=lifespan)
    app.state.onecam = oc
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def this_page_only(request: Request, call_next):
        """No other website may start the camera or see the picture (cross-site requests, DNS rebinding)."""
        foreign = request.headers.get("sec-fetch-site") in ("cross-site", "same-site") and request.url.path != "/"
        origin = request.headers.get("origin")
        if (request.url.hostname not in (*LOCAL, cfg.host) or foreign
                or (origin and origin != f"{request.url.scheme}://{request.headers.get('host')}")):
            return JSONResponse({"detail": "forbidden"}, 403)
        response = await call_next(request)
        if request.url.path.startswith("/static/"):  # after an update, a cached old script could hide an alert
            response.headers["Cache-Control"] = "no-cache"
        return response

    def page_id(cmd: dict) -> str:
        page = cmd.get("page")
        if not isinstance(page, str) or not 8 <= len(page) <= 64:
            raise HTTPException(400, "a page id is needed")
        return page

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health():
        return {"ok": True, "active": oc.active, "camera": oc.camera.status, "inference": oc.worker.status}

    @app.get("/api/state")
    def state():
        return JSONResponse(oc.state())

    @app.post("/api/heartbeat")
    async def heartbeat(cmd: dict = Body(...)):
        oc.heartbeat(page_id(cmd))
        return {"active": oc.active}

    @app.post("/api/leave")
    async def leave(cmd: dict = Body(...)):
        oc.leave(page_id(cmd))
        return {}

    @app.post("/api/control")
    def control(cmd: dict = Body(...)):
        action = cmd.get("action")
        if action == "start":
            try:
                oc.start_session(page_id(cmd))
            except RuntimeError as e:
                raise HTTPException(503, str(e)) from e
        elif action == "stop":
            oc.stop_session("stopped")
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
            except OSError as e:
                raise HTTPException(500, f"the zone could not be saved: {e}") from e
        elif action == "remove_zone":
            try:
                oc.remove_zone()
            except OSError as e:
                raise HTTPException(500, f"the change could not be saved: {e}") from e
        else:
            raise HTTPException(400, f"unknown action {action!r}")
        return oc.state()

    @app.post("/api/expect-page")
    async def expect_page():
        """The launcher asks this before it opens a page: 409 if the app is already shutting down."""
        if closing:
            return JSONResponse({"app": "OneCam"}, 409)
        oc.expect_page()
        return {"app": "OneCam"}

    @app.get("/stream.mjpg")
    async def stream():
        async def gen():
            last = None
            while oc.active:
                key, jpg = await run_in_threadpool(oc.display_frame)
                if key != last or key == "nosignal":
                    last = key
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                await asyncio.sleep(0.5 if key == "nosignal" else 0.04)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    return app
