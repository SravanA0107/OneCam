"""Camera capture thread with an explicit reconnect state machine. The device is open only between start() and stop()."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Callable

import cv2

from app.frames import LatestFrame

log = logging.getLogger("onecam.camera")

CONNECTED, DISCONNECTED, RECONNECTING, OFF = "CONNECTED", "DISCONNECTED", "RECONNECTING", "OFF"
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


def opencv_factory(index: int, backend: str, width: int, height: int, fps: float = 0):
    def open_capture():
        cap = cv2.VideoCapture(index, BACKENDS.get(backend, cv2.CAP_ANY))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            cap.set(cv2.CAP_PROP_FPS, fps)
        # After the size: DirectShow resets the pixel format on a size change, and raw YUY2 is only 5 FPS at 720p.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            return None
        return cap
    return open_capture


class CameraWorker:
    """open_capture() returns an object with read()/release() or None if the device is unavailable."""

    def __init__(self, open_capture: Callable, frames: LatestFrame, width: int = 1280, height: int = 720,
                 backoff_min: float = 0.5, backoff_max: float = 8.0,
                 sleep: Callable[[float], None] | None = None, stall_s: float = 3.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.open_capture, self.frames = open_capture, frames
        self.stall_s, self._clock = stall_s, clock
        self._last_ok = clock()
        self.width, self.height = width, height
        self.backoff_min, self.backoff_max = backoff_min, backoff_max
        self.backoff = backoff_min
        self.status = OFF
        self.cap = None
        self._stop = threading.Event()
        self._sleep = sleep or self._stop.wait  # stop() interrupts the back-off
        self._times: deque[float] = deque(maxlen=60)
        self._thread: threading.Thread | None = None

    @property
    def status(self) -> str:
        """Some drivers block in read() on unplug instead of failing: no frame for `stall_s` is not CONNECTED."""
        if self._status == CONNECTED and self._clock() - self._last_ok > self.stall_s:
            return DISCONNECTED
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        if value == CONNECTED:
            self._last_ok = self._clock()
        self._status = value

    # -- state machine -----------------------------------------------------------
    def step(self) -> str:
        if self.cap is None:
            self.status = RECONNECTING
            self.cap = self.open_capture()
            if self.cap is None:
                self._fail("open failed")
            else:
                self.status = CONNECTED
                self.backoff = self.backoff_min
            return self.status
        ok, img = self.cap.read()
        if not ok or img is None:
            self._fail("read failed")
            return self.status
        if img.shape[1] != self.width or img.shape[0] != self.height:
            img = cv2.resize(img, (self.width, self.height))
        self.frames.put(img)
        self._times.append(time.monotonic())
        self.status = CONNECTED
        return self.status

    def _fail(self, why: str) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:  # noqa: BLE001
                pass
            self.cap = None
        if self._status == CONNECTED:
            log.warning("camera %s; reconnecting", why)
        self.status = DISCONNECTED
        self.frames.clear()  # never keep showing a frozen frame as live
        self._sleep(self.backoff)
        self.backoff = min(self.backoff * 2, self.backoff_max)

    # -- thread ------------------------------------------------------------------
    @property
    def fps(self) -> float:
        t = list(self._times)
        if len(t) < 2 or t[-1] == t[0] or time.monotonic() - t[-1] > 1.0:
            return 0.0
        return (len(t) - 1) / (t[-1] - t[0])

    @property
    def open(self) -> bool:
        """True while the capture thread lives, so while the device may be in use."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread and self._stop.is_set():
            self._thread.join(timeout=5)  # the previous run is still closing the device
        if self.open:
            if self._stop.is_set():
                raise RuntimeError("the camera driver is still busy; try again in a few seconds")
            return
        self._stop.clear()
        self._times.clear()
        self.backoff, self.status = self.backoff_min, RECONNECTING
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self.step()
                except Exception:  # noqa: BLE001
                    log.exception("camera loop error")
                    self._fail("exception")
        finally:  # the thread that uses the device releases it, also when stop() came while it was being opened
            cap, self.cap = self.cap, None
            if cap is not None:
                cap.release()
            self.frames.clear()
            self.status = OFF

    def stop(self) -> bool:
        """Release the device. False if the driver has not returned yet; the thread then releases it when it does."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.frames.clear()
        return not self.open
