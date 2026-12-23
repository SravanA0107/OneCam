"""What the dataset scripts share: classes, folders, box helpers and the pretrained detector used for `person` labels."""
from __future__ import annotations

import base64
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import requests

from app.config import REPO_ROOT, load_config

CLASSES = ["person", "barcode", "clean_hand", "dirty_hand", "dirt_mark"]
PERSON, BARCODE, CLEAN_HAND, DIRTY_HAND, DIRT_MARK = range(5)
SPLITS = ("train", "valid", "test")
TEACHER, TEACHER_CONFIDENCE = "rfdetr-medium", 0.6
Box = list  # [left, top, width, height]

CONFIG = load_config()  # also reads .env
DATA_DIR = Path(os.environ.get("ONECAM_DATA_DIR") or REPO_ROOT / "data")


def intersection(a: Box, b: Box) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def iou(a: Box, b: Box) -> float:
    inter = intersection(a, b)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def containment(a: Box, b: Box) -> float:
    """Intersection over the smaller box: catches a partial box inside a full one."""
    return intersection(a, b) / (min(a[2] * a[3], b[2] * b[3]) + 1e-9)


def is_really_a_hand(person: Box, hand: Box) -> bool:
    """The COCO model calls a close-up hand a person: such a box holds the hand and is not much larger."""
    return containment(person, hand) > 0.6 and person[2] * person[3] < 3 * hand[2] * hand[3]


def detect_people(image: np.ndarray) -> list[Box]:
    """Person boxes in pixels from the COCO checkpoint, through the local Inference server."""
    jpeg = base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    r = requests.post(f"{CONFIG.inference_url}/infer/object_detection", timeout=120,
                      headers={"Authorization": f"Bearer {CONFIG.api_key}"},
                      json={"model_id": TEACHER, "confidence": TEACHER_CONFIDENCE, "class_filter": ["person"],
                            "image": {"type": "base64", "value": jpeg}})
    r.raise_for_status()
    return [[p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["width"], p["height"]]
            for p in r.json()["predictions"] if p["class"] == "person"]


def label_lines(boxes: list[tuple[int, Box]], width: int, height: int) -> list[str]:
    """YOLO lines for (class, pixel box), clipped to the image; slivers are dropped."""
    lines = []
    for c, (x, y, w, h) in boxes:
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w > 2 and h > 2:
            lines.append(f"{c} {(x + w / 2) / width:.6f} {(y + h / 2) / height:.6f} {w / width:.6f} {h / height:.6f}")
    return lines


def write_label(folder: Path, stem: str, lines: list[str]) -> None:
    (folder / "labels" / f"{stem}.txt").write_text("".join(f"{line}\n" for line in lines))


def new_split(out: Path, split: str, *extra: str) -> Path:
    """An empty <out>/<split> with images/ and labels/."""
    folder = out / split
    for name in ("images", "labels", *extra):
        shutil.rmtree(folder / name, ignore_errors=True)
        (folder / name).mkdir(parents=True)
    return folder
