"""Workflow engines that live across HTTP requests: one per (api key, video_identifier).

POST /workflows/run builds new block instances for every request, so trackers, stabilisers, class locks and sink
cooldowns forget everything between frames. Keeping the engine is what InferencePipeline does for a stream.
Standard library only, so it is testable without the inference package.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


def _is_image(value: Any) -> bool:
    return isinstance(value, dict) and "type" in value and "value" in value


def video_identifier(inputs: dict) -> str:
    for value in inputs.values():
        if _is_image(value) and isinstance(value.get("video_metadata"), dict):
            return str(value["video_metadata"].get("video_identifier") or "")
    return ""


def signature(specification: dict, inputs: dict) -> str:
    """Changes with the specification and every non-image input (zone, model_id, confidence, ...).

    Blocks read some parameters only when a track store is created, so new values need a new engine."""
    static = {k: v for k, v in inputs.items() if not _is_image(v)}
    return hashlib.sha256(json.dumps([specification, static], sort_keys=True, default=str).encode()).hexdigest()


class _Session:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.engine: Any = None
        self.signature: str | None = None
        self.last_used = 0.0
        self.users = 0

    def drop(self) -> None:
        engine, self.engine, self.signature = self.engine, None, None
        if engine is not None:
            engine.close()


class EngineSessions:
    def __init__(self, build: Callable[[dict, str | None], Any], max_sessions: int = 4, max_idle_s: float = 1.5,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._build, self._max, self._idle, self._clock = build, max_sessions, max_idle_s, clock
        self._sessions: OrderedDict[tuple, _Session] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def _acquire(self, key: tuple) -> _Session:
        """The session for `key`; idle sessions expire and the least recently used ones over the cap are closed."""
        with self._lock:
            now, unused = self._clock(), []
            session = self._sessions.pop(key, None) or _Session()
            for k, s in list(self._sessions.items()):  # oldest first; a session in use is never closed
                if s.users == 0 and (now - s.last_used > self._idle or len(self._sessions) >= self._max):
                    unused.append(self._sessions.pop(k))
            session.users += 1
            self._sessions[key] = session
        for s in unused:
            s.drop()
        return session

    def run(self, specification: dict, inputs: dict, api_key: str | None) -> Any:
        session = self._acquire((api_key, video_identifier(inputs)))
        try:
            with session.lock:  # frames of one session run in order
                sig = signature(specification, inputs)
                if session.signature != sig or self._clock() - session.last_used > self._idle:
                    session.drop()  # changed settings, or a gap long enough to be an outage: start clean
                    session.engine, session.signature = self._build(specification, api_key), sig
                try:
                    return session.engine.run(runtime_parameters=inputs, serialize_results=True)
                except Exception:
                    session.drop()  # never continue from a half-updated state
                    raise
                finally:
                    session.last_used = self._clock()
        finally:
            with self._lock:
                session.users -= 1
