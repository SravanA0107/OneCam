"""Single-slot latest-frame buffer: writers overwrite, readers always get the newest frame."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    seq: int
    image: np.ndarray
    ts: float  # time.monotonic() at capture
    wall_ts: float  # time.time() at capture


class LatestFrame:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0

    def put(self, image: np.ndarray, ts: float | None = None) -> Frame:
        with self._cond:
            self._seq += 1
            self._frame = Frame(self._seq, image, ts if ts is not None else time.monotonic(), time.time())
            self._cond.notify_all()
            return self._frame

    def clear(self) -> None:
        with self._cond:
            self._frame = None
            self._cond.notify_all()

    def latest(self) -> Frame | None:
        with self._cond:
            return self._frame

    def wait_newer(self, seq: int, timeout: float) -> Frame | None:
        """Return the newest frame with seq > `seq`, or None on timeout. Older frames are skipped."""
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None and self._frame.seq > seq, timeout)
            f = self._frame
            return f if f is not None and f.seq > seq else None
