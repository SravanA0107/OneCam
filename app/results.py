"""Normalise Workflow outputs into the operator state. Every key is optional."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


def predictions(value: Any) -> list[dict]:
    """Accept sv-serialised {'predictions': [...]}, a bare list, nested lists, or None."""
    if value is None:
        return []
    if isinstance(value, dict):
        return predictions(value.get("predictions", []))
    if isinstance(value, list):
        out: list[dict] = []
        for item in value:
            if isinstance(item, dict) and "predictions" in item:
                out.extend(predictions(item))
            elif isinstance(item, list):
                out.extend(predictions(item))
            elif isinstance(item, dict):
                out.append(item)
        return out
    return []


def _jpeg_from_image_output(value: Any) -> bytes | None:
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict):
        value = value.get("value")
    if not isinstance(value, str) or not value:
        return None
    try:
        raw = base64.b64decode(value)
    except Exception:  # noqa: BLE001
        return None
    if raw[:2] == b"\xff\xd8":
        return raw
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def _inside(p: dict, box: dict) -> bool:
    try:
        return (abs(p["x"] - box["x"]) <= box["width"] / 2) and (abs(p["y"] - box["y"]) <= box["height"] / 2)
    except (KeyError, TypeError):
        return False


@dataclass
class Result:
    seq: int
    received_ts: float
    captured_ts: float | None = None  # when the camera delivered the frame; set by the worker
    annotated_jpeg: bytes | None = None
    zone_status: str = "UNKNOWN"
    people: list[dict] = field(default_factory=list)
    people_in_zone: list[dict] = field(default_factory=list)
    barcodes: list[dict] = field(default_factory=list)
    hands: list[dict] = field(default_factory=list)
    dirt_marks: list[dict] = field(default_factory=list)
    smoothed: tuple[str, str] | None = None  # (zone, hand) verdicts from VerdictSmoother, set by the worker

    @property
    def hand_status(self) -> str:
        if not self.hands:
            return "NONE"
        if any(h.get("class") == "dirty_hand" for h in self.hands):
            return "DIRTY"
        if any(_inside(d, h) for d in self.dirt_marks for h in self.hands):
            return "DIRTY"
        return "CLEAN"

    def summary(self) -> dict:
        zone, hand = self.smoothed or (self.zone_status, self.hand_status)
        return {
            "zone_status": zone,
            "zone_status_raw": self.zone_status,
            "hand_status_raw": self.hand_status,
            "people": len(self.people),
            "people_in_zone": len(self.people_in_zone),
            "tracker_ids": sorted({p["tracker_id"] for p in self.people if p.get("tracker_id") is not None}),
            "barcodes": self.barcodes,
            "hands": [{"state": "DIRTY" if h.get("class") == "dirty_hand" else "CLEAN",
                       "confidence": round(float(h.get("confidence", 0.0)), 3)} for h in self.hands],
            "hand_status": hand,
            "dirt_marks": len(self.dirt_marks),
        }


def overlay_barcode_values(jpeg: bytes | None, barcodes: list[dict]) -> bytes | None:
    """Write each decoded value (or UNREADABLE) above its barcode box on the natively annotated frame.

    The only overlay the Workflow cannot draw itself: native label blocks label a box with its own class,
    not with another block's output (the decoder runs on crops)."""
    if not jpeg or not barcodes:
        return jpeg
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jpeg
    for b in barcodes:
        x, y, w, h = (float(v or 0) for v in b["box"])
        text = b["value"] or "UNREADABLE"
        ok = b["value"] is not None
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        x0, y0 = int(x - w / 2), max(th + 10, int(y - h / 2) - 6)
        cv2.rectangle(img, (x0, y0 - th - 10), (x0 + tw + 12, y0 + 4), (32, 32, 32) if ok else (0, 140, 255), -1)
        cv2.putText(img, text, (x0 + 6, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255) if ok else (20, 20, 20), 2, cv2.LINE_AA)
    good, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return enc.tobytes() if good else jpeg


def parse_outputs(outputs: Any, seq: int, received_ts: float) -> Result:
    if isinstance(outputs, list):
        outputs = outputs[0] if outputs else {}
    if not isinstance(outputs, dict):
        outputs = {}
    people = predictions(outputs.get("people"))
    in_zone = predictions(outputs.get("people_in_zone"))
    status = outputs.get("zone_status")
    if isinstance(status, list):
        status = status[0] if status else None
    if status not in ("ALERT", "CLEAR"):
        status = ("ALERT" if in_zone else "CLEAR") if "people_in_zone" in outputs else "UNKNOWN"
    barcodes = []
    if "barcode_boxes" in outputs:
        # Unified workflow: RF-DETR boxes and the native decoder's per-crop reads arrive as two aligned lists
        # (one decoder result per dynamic crop, same order). A crop with no read is UNREADABLE (value None):
        # a value is only ever shown when the decoder returned it.
        boxes = predictions(outputs.get("barcode_boxes"))
        reads = outputs.get("barcode_reads") or []
        for i, b in enumerate(boxes):
            r = predictions(reads[i]) if i < len(reads) else []
            # The crop is padded, so a neighbouring code can be in it: a read counts only inside its own box.
            decoded = next((x.get("data") for x in r if x.get("data") not in ("", None) and _inside(x, b)), None)
            barcodes.append({"value": decoded, "confidence": round(float(b.get("confidence", 0.0) or 0.0), 3),
                             "box": [b.get("x"), b.get("y"), b.get("width"), b.get("height")]})
    hands = [h for h in predictions(outputs.get("hands")) if h.get("class") in ("clean_hand", "dirty_hand")]
    return Result(seq=seq, received_ts=received_ts,
                  annotated_jpeg=overlay_barcode_values(_jpeg_from_image_output(outputs.get("annotated")), barcodes),
                  zone_status=status, people=people, people_in_zone=in_zone, barcodes=barcodes,
                  hands=hands, dirt_marks=predictions(outputs.get("dirt_marks")))
