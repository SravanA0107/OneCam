"""Short-term smoothing of the operator verdicts (safety alert, hand condition) and of the barcode list.

Per-frame detections flicker near the confidence threshold. The alert is asymmetric on purpose: it raises on
the first frame and clears only after `alert_hold_s` without anyone in the zone. The hand verdict is a majority
vote over `vote_window_s` (ties -> DIRTY) and ends once no hand has been seen for `hand_gone_s`.
Timing only: it never creates a detection, and reset() drops all history on any outage.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


class VerdictSmoother:
    def __init__(self, alert_hold_s: float = 1.0, vote_window_s: float = 1.5, hand_gone_s: float = 0.6) -> None:
        self.alert_hold_s, self.vote_window_s, self.hand_gone_s = alert_hold_s, vote_window_s, hand_gone_s
        self.reset()

    def reset(self) -> None:
        self._last_alert: float | None = None
        self._votes: deque[tuple[float, bool]] = deque()

    def update(self, ts: float, zone_status: str, hand_status: str) -> tuple[str, str]:
        if zone_status == "ALERT":
            self._last_alert = ts
        elif zone_status == "CLEAR" and self._last_alert is not None and ts - self._last_alert < self.alert_hold_s:
            zone_status = "ALERT"
        if hand_status in ("CLEAN", "DIRTY"):
            self._votes.append((ts, hand_status == "DIRTY"))
        if self._votes and ts - self._votes[-1][0] > self.hand_gone_s:
            self._votes.clear()
        while self._votes and ts - self._votes[0][0] > self.vote_window_s:
            self._votes.popleft()
        if not self._votes:
            return zone_status, "NONE"
        dirty = sum(d for _, d in self._votes)
        return zone_status, "DIRTY" if dirty * 2 >= len(self._votes) else "CLEAN"


def _iou(a: list, b: list) -> float:
    """Boxes as [centre x, centre y, width, height]."""
    w = min(a[0] + a[2] / 2, b[0] + b[2] / 2) - max(a[0] - a[2] / 2, b[0] - b[2] / 2)
    h = min(a[1] + a[3] / 2, b[1] + b[3] / 2) - max(a[1] - a[3] / 2, b[1] - b[3] / 2)
    inter = max(0.0, w) * max(0.0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter else 0.0


@dataclass
class _Label:
    box: list
    confidence: float
    seen: float
    reads: deque = field(default_factory=deque)  # (time, value)
    sure: deque = field(default_factory=deque)  # times with a confident box

    def value(self, need: int) -> str | None:
        """The value that `need` of the last 2 x need - 1 reads agree on."""
        last = [v for _, v in self.reads][1 - 2 * need:] if need > 1 else [v for _, v in self.reads][-1:]
        return next((v for v, n in Counter(last).items() if n >= need), None)


class BarcodeTracker:
    """Which barcode boxes the operator sees. The Workflow passes on every possible barcode, also very unsure ones.

    A value is shown once `reads` of the last reads of the same label within `window_s` agree (2 of 3). It is dropped when
    it has not been read again for `window_s`, or `gone_s` after the last box. A label without a value is shown as UNREADABLE
    only if the detector was sure (`unread_confidence`) in `sightings` frames of the window. Everything else is not shown.
    No value is ever made up.
    """

    def __init__(self, unread_confidence: float = 0.7, reads: int = 2, sightings: int = 3, window_s: float = 1.5,
                 gone_s: float = 0.4) -> None:
        self.unread_confidence, self.need, self.sightings = unread_confidence, reads, sightings
        self.window_s, self.gone_s = window_s, gone_s
        self.reset()

    def reset(self) -> None:
        self._labels: list[_Label] = []

    def update(self, ts: float, candidates: list[dict]) -> list[dict]:
        self._labels = [k for k in self._labels if ts - k.seen <= self.window_s]  # remembered longer than shown
        matched: list[_Label] = []
        # Read ones first, so that an unsure second box on the same label cannot take its place.
        for c in sorted(candidates, key=lambda c: (c["value"] is None, -c["confidence"])):
            if None in c["box"] or any(_iou(c["box"], m.box) > 0.2 for m in matched):
                continue
            free = [k for k in self._labels if not any(k is m for m in matched)]
            label = max(free, key=lambda k: _iou(c["box"], k.box), default=None)
            if label is None or _iou(c["box"], label.box) < 0.2:  # moved too far: the same value is the same label
                label = next((k for k in free if c["value"] and k.value(1) == c["value"]), None)
            if label is None:
                label = _Label(c["box"], c["confidence"], ts)
                self._labels.append(label)
            label.box, label.confidence, label.seen = c["box"], c["confidence"], ts
            if c["value"]:
                label.reads.append((ts, c["value"]))
            if c["confidence"] >= self.unread_confidence:
                label.sure.append(ts)
            matched.append(label)
        shown = []
        for k in self._labels:
            while k.reads and ts - k.reads[0][0] > self.window_s:
                k.reads.popleft()
            while k.sure and ts - k.sure[0] > self.window_s:
                k.sure.popleft()
            value = k.value(self.need)
            if ts - k.seen <= self.gone_s and (value or (not k.reads and len(k.sure) >= self.sightings)):
                shown.append({"value": value, "confidence": k.confidence, "box": k.box})
        return shown
