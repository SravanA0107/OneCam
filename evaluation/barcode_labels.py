"""Printable barcode labels through the full Workflow at webcam sizes (rendered PDF, not a camera photo).

Each label is shown in a 1280x720 frame at several heights, straight and tilted, with noise and slight blur. The
expected text comes from decoding the full-resolution render.

    python evaluation/barcode_labels.py --out results/barcode_labels.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pypdfium2
import zxingcpp

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from app.config import load_config  # noqa: E402
from app.frames import LatestFrame  # noqa: E402
from app.inference import WorkflowClient  # noqa: E402
from app.results import parse_outputs  # noqa: E402

HEIGHTS, TILTS = (0.95, 0.70, 0.45, 0.30), (0, 6)
ZONE = [[0, 0], [1279, 0], [1279, 719]]


def labels(pdf: Path) -> list[tuple[str, np.ndarray]]:
    """(expected text, image with margin) for every barcode in the PDF."""
    out = []
    for page in pypdfium2.PdfDocument(str(pdf)):
        image = cv2.cvtColor(np.array(page.render(scale=300 / 72).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR)
        for code in zxingcpp.read_barcodes(image):
            corners = [getattr(code.position, c) for c in ("top_left", "top_right", "bottom_right", "bottom_left")]
            xs, ys = [c.x for c in corners], [c.y for c in corners]
            m = int(0.25 * max(max(xs) - min(xs), max(ys) - min(ys)))
            out.append((code.text, image[max(0, min(ys) - m):max(ys) + m, max(0, min(xs) - m):max(xs) + m]))
    return out


def scene(label: np.ndarray, height: float, tilt: float, rng: np.random.Generator) -> np.ndarray:
    scale = min(height * 720 / label.shape[0], 1280 / label.shape[1])
    label = cv2.resize(label, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.clip(np.full((720, 1280, 3), (96, 104, 110)) + rng.normal(0, 4, (720, 1280, 3)), 0, 255).astype(np.uint8)
    y, x = (720 - label.shape[0]) // 2, (1280 - label.shape[1]) // 2
    frame[y:y + label.shape[0], x:x + label.shape[1]] = label
    turn = cv2.getRotationMatrix2D((640, 360), tilt, 1)
    return cv2.GaussianBlur(cv2.warpAffine(frame, turn, (1280, 720), borderMode=cv2.BORDER_REPLICATE), (3, 3), 0.7)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", type=Path, default=REPO / "assets/barcodes/onecam_10_barcodes.pdf")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = load_config()
    client = WorkflowClient(cfg.inference_url, cfg.api_key, cfg.workflow_path, timeout=120, video_identifier="label-test")
    client.extra_inputs = dict(cfg.inference.get("workflow_inputs") or {})
    codes, rng, frames = labels(a.pdf), np.random.default_rng(1), LatestFrame()
    printed = {text for text, _ in codes}  # part of a neighbouring label may be in view: its own value is correct
    counts, not_exact = defaultdict(Counter), []
    for text, image in codes:
        for height in HEIGHTS:
            for tilt in TILTS:
                client.new_session()
                outputs = client.run(frames.put(scene(image, height, tilt, rng)), ZONE, 0.5, 8.0)
                shown = parse_outputs(outputs, 0, 0.0).barcodes
                values = {b["value"] for b in shown if b["value"]}
                outcome = ("wrong" if values - printed else "exact" if text in values
                           else "unreadable" if shown else "not located")
                counts[f"{height:.0%} of frame height"][outcome] += 1
                if outcome != "exact":
                    not_exact.append({"label": text, "height": height, "tilt": tilt, "outcome": outcome})
    result = {"labels": len(codes), "by_size": counts, "not_exact": not_exact}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
