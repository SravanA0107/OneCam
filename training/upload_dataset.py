"""Upload the dataset to a private Roboflow project and keep its splits. Can be interrupted and continued.

Annotations are sent as Pascal VOC, because Roboflow ignores empty YOLO files and an image without objects would then never
reach a dataset version.

    pip install roboflow==1.7.5        # in a separate environment: it replaces the pinned OpenCV
    python -m training.upload_dataset --project <project id> --data <folder from build_dataset.py>
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from training.yolo import CLASSES, CONFIG, SPLITS


def voc(name: str, width: int, height: int, lines: list[str]) -> str:
    objects = ""
    for line in lines:
        c, x, y, w, h = line.split()
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        objects += (f"<object><name>{CLASSES[int(c)]}</name><bndbox><xmin>{x - w / 2:.1f}</xmin><ymin>{y - h / 2:.1f}</ymin>"
                    f"<xmax>{x + w / 2:.1f}</xmax><ymax>{y + h / 2:.1f}</ymax></bndbox></object>")
    return (f"<annotation><folder></folder><filename>{name}</filename><size><width>{width}</width><height>{height}</height>"
            f"<depth>3</depth></size><segmented>0</segmented>{objects}</annotation>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from roboflow.adapters import rfapi  # only this script needs the package

    log = a.data.parent / f"uploaded_{a.project}.jsonl"
    done = {json.loads(line)["file"] for line in log.read_text().splitlines()} if log.exists() else set()
    todo = [(split, f) for split in SPLITS for f in sorted((a.data / split / "images").glob("*.jpg"))
            if f"{split}/{f.name}" not in done]
    lock, failed = threading.Lock(), []

    def upload(job: tuple[str, Path]) -> None:
        split, f = job
        height, width = cv2.imread(str(f)).shape[:2]
        lines = (a.data / split / "labels" / f"{f.stem}.txt").read_text().splitlines()
        error = ""
        for attempt in range(4):
            try:
                image = rfapi.upload_image(CONFIG.api_key, a.project, str(f), split=split, batch_name=a.data.name)
                rfapi.save_annotation(CONFIG.api_key, a.project, f"{f.stem}.xml", voc(f.name, width, height, lines),
                                      image["id"], overwrite=True, add_to_dataset=True)
            except Exception as e:  # noqa: BLE001  network or rate limit
                error = str(e).replace(CONFIG.api_key, "***")[:200]
                time.sleep(2 * (attempt + 1))
                continue
            with lock, log.open("a") as out:
                out.write(json.dumps({"file": f"{split}/{f.name}", "id": image["id"]}) + "\n")
            return
        failed.append((f.name, error))

    print(f"{len(todo)} to upload, {len(done)} already there")
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(upload, todo))
    print(f"{len(failed)} failed: {failed[:5]}")


if __name__ == "__main__":
    main()
