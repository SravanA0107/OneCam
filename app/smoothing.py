"""Short-term smoothing of the two operator verdicts (safety alert, hand condition).

Per-frame detections flicker near the confidence threshold. The alert is asymmetric on purpose: it raises on
the first frame and clears only after `alert_hold_s` without anyone in the zone. The hand verdict is a majority
vote over `vote_window_s` (ties -> DIRTY) and ends once no hand has been seen for `hand_gone_s`.
Timing only: it never creates a detection, and reset() drops all history on any outage.
"""
from __future__ import annotations

from collections import deque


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
