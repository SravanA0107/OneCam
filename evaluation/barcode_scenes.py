"""Printable labels held in front of real photos, through the full Workflow and the app's barcode rules.

The label sheets are rendered as a 1280x720 webcam would see them at a random distance, tilt, light and focus, with noise, motion
blur and JPEG compression, and pasted into photos of the test split. Six frames per scene. Every fifth scene has no label.
These are simulated views, not camera pictures of paper.

    python -m evaluation.barcode_scenes        # needs the Inference server and $ONECAM_DATA_DIR
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pypdfium2
import zxingcpp

from app.config import REPO_ROOT, load_config
from app.frames import LatestFrame
from app.inference import WorkflowClient
from app.results import parse_outputs, predictions
from app.smoothing import BarcodeTracker

W, H, FOCAL = 1280, 720, 1325.0  # px; a webcam with a horizontal view of about 52 degrees
PX_PER_MM, FRAMES, FPS = 8, 6, 8
ZONE = [[0, 0], [1279, 0], [1279, 719]]
DISTANCE_MM = {"sheet of 5 large labels": (450, 1000), "large label, 190 mm": (250, 1000),
               "sheet of 5 small labels": (300, 600), "small label, 92 mm": (180, 600)}
NONE = "no label"


def pieces() -> dict[str, list[np.ndarray]]:
    def pages(name: str) -> list[np.ndarray]:
        pdf = pypdfium2.PdfDocument(str(REPO_ROOT / "assets/barcodes" / name))
        return [cv2.cvtColor(np.array(p.render(scale=PX_PER_MM * 25.4 / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
                for p in pdf]
    mm, large, small = PX_PER_MM, pages("onecam_10_barcodes.pdf"), pages("onecam_demo_sheet.pdf")[0]
    strips = [p[(14 + 54 * i) * mm:(64 + 54 * i) * mm, 10 * mm:200 * mm] for p in large for i in range(5)]
    cut = []
    for code in codes_in(small):
        x, y = code[1].mean(axis=0).astype(int)
        cut.append(small[max(0, y - 34 * mm):y + 22 * mm, max(0, x - 46 * mm):x + 46 * mm])
    return dict(zip(DISTANCE_MM, (large, strips, [small], cut)))


def codes_in(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """(value, corners of the bars) of every code in a clean render."""
    out = []
    for code in zxingcpp.read_barcodes(image, formats=zxingcpp.BarcodeFormat.Code128):
        points = [getattr(code.position, c) for c in ("top_left", "top_right", "bottom_right", "bottom_left")]
        x0, x1 = min(p.x for p in points), max(p.x for p in points)
        y0 = y1 = int(np.mean([p.y for p in points]))
        dark = image[:, x0 + 2, 0] < 128  # the first bar shows how high the bars are
        while y0 > 0 and dark[y0 - 1]:
            y0 -= 1
        while y1 < len(dark) - 1 and dark[y1 + 1]:
            y1 += 1
        out.append((code.text, np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
    return out


def rotation(degrees: np.ndarray) -> np.ndarray:
    turn = np.eye(3)
    for axis, angle in enumerate(np.radians(degrees)):
        i, j = [k for k in range(3) if k != axis]
        r = np.eye(3)
        r[i, i] = r[j, j] = np.cos(angle)
        r[i, j], r[j, i] = -np.sin(angle), np.sin(angle)
        turn = r @ turn
    return turn


def view(rng: np.random.Generator, photo: np.ndarray, label: np.ndarray, codes: list, distance: float) -> tuple[np.ndarray, list]:
    """The frame, and (value, x, y, bar width in px) of every code that is completely in it."""
    h, w = label.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    turn = rotation(np.array([*rng.uniform(-22, 22, 2), rng.uniform(-12, 12)]))
    points = np.c_[(corners - [w / 2, h / 2]) / PX_PER_MM, np.zeros(4)] @ turn.T + [0, 0, distance]
    centre = [W / 2 + rng.uniform(-0.12, 0.12) * W, H / 2 + rng.uniform(-0.1, 0.1) * H]
    project = cv2.getPerspectiveTransform(corners.astype(np.float32),
                                          (FOCAL * points[:, :2] / points[:, 2:] + centre).astype(np.float32))
    ink, paper = rng.uniform(25, 60), rng.uniform(170, 240) * np.array([rng.uniform(0.92, 1.05), 1, rng.uniform(0.95, 1.05)])
    shrink = 2 * FOCAL / distance / PX_PER_MM  # drawn at twice the size, then averaged
    fine = cv2.GaussianBlur(label, (0, 0), 0.45 / shrink) if shrink < 0.7 else label
    twice = np.diag([2.0, 2.0, 1.0]) @ project
    page = cv2.warpPerspective(fine.astype(np.float32) / 255 * (paper - ink) + ink, twice, (2 * W, 2 * H))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), twice, (2 * W, 2 * H))
    page, mask = (cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in (page, mask))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    light = 1 + rng.uniform(0, 0.35) * ((xx - W / 2) * np.cos(angle) + (yy - H / 2) * np.sin(angle)) / W
    frame = photo * (1 - mask[..., None]) + np.clip(page * light[..., None], 0, 255) * mask[..., None]
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), rng.uniform(0.5, 1.1))
    if rng.random() < 0.3:  # motion
        n = int(rng.integers(3, 8))
        line = np.zeros((n, n), np.float32)
        line[n // 2] = 1
        line = cv2.warpAffine(line, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1), (n, n))
        frame = cv2.filter2D(frame, -1, line / line.sum())
    frame = np.clip(frame + rng.normal(0, rng.uniform(2, 6), frame.shape), 0, 255).astype(np.uint8)
    inside = []
    for value, quad in codes:
        q = cv2.perspectiveTransform(quad[None], project)[0]
        if q.min() >= 4 and q[:, 0].max() <= W - 4 and q[:, 1].max() <= H - 4:
            inside.append((value, *q.mean(axis=0), float(np.linalg.norm(q[1] - q[0])) / (11 * len(value) + 35)))
    return cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], 1), inside


def fill(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    s = max(W / image.shape[1], H / image.shape[0])
    image = cv2.resize(image, None, fx=s + 0.002, fy=s + 0.002)
    y, x = (image.shape[0] - H) // 2, (image.shape[1] - W) // 2
    return image[y:y + H, x:x + W]


def over(box: list, code: tuple) -> bool:
    return abs(box[0] - code[1]) < box[2] / 2 and abs(box[1] - code[2]) < box[3] / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", type=int, default=100)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/barcode_scenes.json")
    a = ap.parse_args()
    cfg = load_config()
    confidence = float(cfg.inference["confidence"])
    labels = {kind: [(image, codes_in(image)) for image in images] for kind, images in pieces().items()}
    printed = {value for group in labels.values() for _, codes in group for value, _ in codes}
    folder = Path(os.environ.get("ONECAM_DATA_DIR") or "data") / "dataset/test/images"
    photos = [f for kind in ("clean_real", "people", "dirty_real") for f in sorted(folder.glob(f"{kind}__*"))]

    def scene(i: int) -> dict:
        rng = np.random.default_rng(1000 + i)
        kind, photo = [*DISTANCE_MM, NONE][i % 5], fill(photos[int(rng.integers(len(photos)))])
        if kind != NONE:
            image, codes = labels[kind][int(rng.integers(len(labels[kind])))]
            near, far = DISTANCE_MM[kind]
            distance, seed = float(np.exp(rng.uniform(np.log(near), np.log(far)))), int(rng.integers(1 << 30))
        client = WorkflowClient(cfg.inference_url, cfg.api_key, cfg.workflow_path, timeout=120, video_identifier=f"scene-{i}")
        client.extra_inputs = dict(cfg.inference.get("workflow_inputs") or {})
        client.spec["outputs"].append({"type": "JsonField", "name": "raw", "selector": "$steps.detector.predictions"})
        tracker, frames, wrong, inside = BarcodeTracker(), LatestFrame(), 0, []
        for t in range(FRAMES):
            frame = photo
            if kind != NONE:  # the same pose, moving away slowly
                frame, inside = view(np.random.default_rng(seed), photo, image, codes, distance * (1 + 0.012 * t))
            frame = np.clip(frame + np.random.default_rng(100 * i + t).normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
            outputs = client.run(frames.put(frame), ZONE, confidence, FPS)[0]
            shown = tracker.update(t / FPS, parse_outputs(outputs, t, 0.0).barcodes)
            wrong += sum(b["value"] is not None and b["value"] not in printed for b in shown)
        raw = [([p["x"], p["y"], p["width"], p["height"]], p["confidence"]) for p in predictions(outputs["raw"])
               if p["class"] == "barcode"]
        return {"kind": kind, "wrong": wrong, "boxes": len(shown), "codes": [
            {"bar": c[3], "read": any(b["value"] == c[0] for b in shown), "shown": any(over(b["box"], c) for b in shown),
             "score": max((s for box, s in raw if over(box, c)), default=0.0)} for c in inside]}

    with ThreadPoolExecutor(2) as pool:
        scenes = list(pool.map(scene, range(a.scenes)))

    def summary(codes: list[dict]) -> dict:
        return {"codes": len(codes), "value_shown": sum(c["read"] for c in codes),
                "unreadable_shown": sum(c["shown"] and not c["read"] for c in codes),
                "detector_score_below_slider": sum(c["score"] < confidence for c in codes)}
    groups, bars = defaultdict(list), defaultdict(list)
    for s in scenes:
        for c in s["codes"]:
            groups[s["kind"]].append(c)
            bars["under 1.5 px" if c["bar"] < 1.5 else "1.5 to 2 px" if c["bar"] < 2 else
                 "2 to 3 px" if c["bar"] < 3 else "3 px or more"].append(c)
    result = {"confidence": confidence, "scenes": len(scenes), "all": summary([c for s in scenes for c in s["codes"]]),
              "wrong_values": sum(s["wrong"] for s in scenes), "scenes_without_label": sum(s["kind"] == NONE for s in scenes),
              "boxes_without_label": sum(s["boxes"] for s in scenes if s["kind"] == NONE),
              "by_label": {k: summary(groups[k]) for k in DISTANCE_MM},
              "by_narrowest_bar": {k: summary(v) for k, v in sorted(bars.items())}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
