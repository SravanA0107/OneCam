"""Score the detector on a held-out YOLO split, per image source, through the local Inference server.

Reports per class AP50, and the objects found and false boxes at the operating confidence. Also reports the per-hand
clean/dirty decision: a hand counts once a hand box, clean or dirty, reaches the confidence. It is dirty when a dirty_hand box
on it reaches `--dirty-ratio` x confidence (the Workflow), or also when a dirt_mark lies inside its box (the operator page).
Real and synthetic sources are never pooled. The source is the file-name prefix before "__".

    python -m evaluation.evaluate --model models/onecam-v4 --data <split with images/ and labels/> --out results/test.json
"""
from __future__ import annotations

import argparse
import base64
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from app.config import load_config

CLASSES = ["person", "barcode", "clean_hand", "dirty_hand", "dirt_mark"]
HANDS = ("clean_hand", "dirty_hand")
Box = list  # [x0, y0, x1, y1], relative to the image size


def iou(a: Box, b: Box) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(mark: Box, hand: Box) -> bool:
    x, y = (mark[0] + mark[2]) / 2, (mark[1] + mark[3]) / 2
    return hand[0] <= x <= hand[2] and hand[1] <= y <= hand[3]


def match(predictions: list[dict], truth: list[Box], threshold: float = 0.5) -> list[tuple[float, bool]]:
    """Greedy one-to-one matching by descending confidence -> (confidence, is true positive) per prediction."""
    free, out = set(range(len(truth))), []
    for p in sorted(predictions, key=lambda p: -p["confidence"]):
        best = max(free, key=lambda k: iou(p["box"], truth[k]), default=None)
        hit = best is not None and iou(p["box"], truth[best]) >= threshold
        if hit:
            free.remove(best)
        out.append((p["confidence"], hit))
    return out


def average_precision(matches: list[tuple[float, bool]], positives: int) -> float | None:
    """Area under the interpolated precision-recall curve."""
    if not positives:
        return None
    hits, precisions, is_hit = 0, [], []
    for n, (_, hit) in enumerate(sorted(matches, key=lambda m: -m[0]), 1):
        hits += hit
        precisions.append(hits / n)
        is_hit.append(hit)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    return sum(p for p, hit in zip(precisions, is_hit) if hit) / positives


def class_scores(images: list[tuple[list[dict], dict[str, list[Box]]]], name: str, confidence: float) -> dict:
    matches = [m for predictions, truth in images
               for m in match([p for p in predictions if p["class"] == name], truth[name])]
    positives = sum(len(truth[name]) for _, truth in images)
    # Matching is greedy by confidence, so the matches above the operating point are the same as without the rest.
    kept = [hit for score, hit in matches if score >= confidence]
    ap = average_precision(matches, positives)
    return {"objects": positives, "AP50": None if ap is None else round(ap, 3),
            "found": sum(kept), "false_boxes": len(kept) - sum(kept)}


def hand_decisions(images, confidence: float, dirty_ratio: float, use_marks: bool) -> dict:
    """[called dirty, labelled hands] for truly dirty and truly clean hands; a box belongs to a hand at IoU >= 0.5."""
    counts, found = {name: [0, 0] for name in HANDS}, 0
    for predictions, truth in images:
        certain = [p["box"] for p in predictions if p["class"] in HANDS and p["confidence"] >= confidence]
        dirty = [p["box"] for p in predictions if p["class"] == "dirty_hand" and p["confidence"] >= dirty_ratio * confidence
                 and any(iou(p["box"], box) >= 0.5 for box in certain)]
        if use_marks:
            sure = [p for p in predictions if p["confidence"] >= confidence]
            marks = [p["box"] for p in sure if p["class"] == "dirt_mark"]
            dirty += [p["box"] for p in sure if p["class"] == "clean_hand" and any(inside(m, p["box"]) for m in marks)]
        for name in HANDS:
            for hand in truth[name]:
                counts[name][0] += any(iou(hand, box) >= 0.5 for box in dirty)
                counts[name][1] += 1
                found += any(iou(hand, box) >= 0.5 for box in certain)
    return {"hands_found": [found, counts["dirty_hand"][1] + counts["clean_hand"][1]],
            "dirty_hands_called_dirty": counts["dirty_hand"],
            "clean_hands_called_dirty": counts["clean_hand"]}


def score(images: list[tuple], confidence: float, dirty_ratio: float) -> dict:
    classes = {c: class_scores(images, c, confidence) for c in CLASSES}
    return {"images": len(images),
            "classes": {c: s for c, s in classes.items() if s["objects"] or s["found"] or s["false_boxes"]},
            "hand_decision": hand_decisions(images, confidence, dirty_ratio, use_marks=False),
            "hand_decision_with_marks": hand_decisions(images, confidence, dirty_ratio, use_marks=True)}


def read_labels(path: Path) -> dict[str, list[Box]]:
    truth = defaultdict(list)
    for line in path.read_text().splitlines():
        c, x, y, w, h = map(float, line.split())
        truth[CLASSES[int(c)]].append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return truth


def detect(session: requests.Session, url: str, model: str, image: Path) -> list[dict]:
    r = session.post(f"{url}/infer/object_detection", timeout=120, json={
        "model_id": model, "confidence": 0.05,
        "image": {"type": "base64", "value": base64.b64encode(image.read_bytes()).decode()}})
    r.raise_for_status()
    body = r.json()
    w, h = body["image"]["width"], body["image"]["height"]
    return [{"class": p["class"], "confidence": p["confidence"],
             "box": [(p["x"] - p["width"] / 2) / w, (p["y"] - p["height"] / 2) / h,
                     (p["x"] + p["width"] / 2) / w, (p["y"] + p["height"] / 2) / h]} for p in body["predictions"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confidence", type=float, help="default: the setting in configs/app.yaml")
    ap.add_argument("--dirty-ratio", type=float, default=0.6)
    a = ap.parse_args()
    cfg = load_config()
    a.confidence = a.confidence or float(cfg.inference["confidence"])
    session = requests.Session()
    if cfg.api_key:
        session.headers["Authorization"] = f"Bearer {cfg.api_key}"
    files = sorted((a.data / "images").glob("*.jpg"))
    with ThreadPoolExecutor(3) as pool:
        predictions = list(pool.map(lambda f: detect(session, cfg.inference_url, a.model, f), files))
    sources = defaultdict(list)
    for f, p in zip(files, predictions):
        source = f.stem.split("__")[0] if "__" in f.stem else a.data.name
        sources[source].append((p, read_labels(a.data / "labels" / f"{f.stem}.txt")))
    result = {"model": a.model, "confidence": a.confidence, "dirty_ratio": a.dirty_ratio,
              "sources": {name: score(images, a.confidence, a.dirty_ratio) for name, images in sources.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["sources"], indent=1))


if __name__ == "__main__":
    main()
