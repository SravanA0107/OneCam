"""Upload the dataset to a private Roboflow project and keep its splits. Can be interrupted and continued.

Annotations are sent as Pascal VOC, because Roboflow ignores empty YOLO files and an image without objects would then never
reach a dataset version.

    python -m training.upload_dataset --data <folder from build_dataset.py> --dry-run       # offline: checks and counts only

    pip install roboflow==1.7.5        # in a separate environment: it replaces the pinned OpenCV
    python -m training.upload_dataset --data <folder from build_dataset.py> --project <project id>
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from xml.etree import ElementTree

import cv2

from training.yolo import CLASSES, CONFIG, SPLITS

ATTEMPTS = 4
Job = tuple[str, Path]  # split, image


def voc(name: str, width: int, height: int, lines: list[str]) -> str:
    objects = ""
    for line in lines:
        c, x, y, w, h = line.split()
        x, y, w, h = float(x) * width, float(y) * height, float(w) * width, float(h) * height
        objects += (f"<object><name>{CLASSES[int(c)]}</name><bndbox><xmin>{x - w / 2:.1f}</xmin><ymin>{y - h / 2:.1f}</ymin>"
                    f"<xmax>{x + w / 2:.1f}</xmax><ymax>{y + h / 2:.1f}</ymax></bndbox></object>")
    return (f"<annotation><folder></folder><filename>{name}</filename><size><width>{width}</width><height>{height}</height>"
            f"<depth>3</depth></size><segmented>0</segmented>{objects}</annotation>")


def annotation(data: Path, job: Job) -> str:
    split, f = job
    height, width = cv2.imread(str(f)).shape[:2]
    return voc(f.name, width, height, (data / split / "labels" / f"{f.stem}.txt").read_text().splitlines())


def uploaded(log: Path) -> set[str]:
    return {json.loads(line)["file"] for line in log.read_text().splitlines()} if log.exists() else set()


def pending(data: Path, done: set[str]) -> list[Job]:
    return [(split, f) for split in SPLITS for f in sorted((data / split / "images").glob("*.jpg"))
            if f"{split}/{f.name}" not in done]


def problem(data: Path, job: Job) -> tuple[str, Counter]:
    """Build what would be sent and check it. Returns an error text, empty if all is well, and the objects per class."""
    try:
        root = ElementTree.fromstring(annotation(data, job))
        width, height = (float(root.findtext(f"size/{k}")) for k in ("width", "height"))
        for box in root.iter("bndbox"):
            x0, y0, x1, y1 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if not (-0.1 <= x0 < x1 <= width + 0.1 and -0.1 <= y0 < y1 <= height + 0.1):
                return f"box outside the image: {x0} {y0} {x1} {y1}", Counter()
    except (AttributeError, IndexError, OSError, ValueError, ElementTree.ParseError) as e:
        return f"{type(e).__name__}: {e}", Counter()
    return "", Counter(o.findtext("name") for o in root.iter("object"))


def dry_run(data: Path, jobs: list[Job], workers: int) -> int:
    """No key, no network and no roboflow package needed. Returns the number of unusable files."""
    counts, bad = {split: Counter() for split in SPLITS}, []
    with ThreadPoolExecutor(workers) as pool:
        for job, (error, objects) in zip(jobs, pool.map(lambda j: problem(data, j), jobs)):
            if error:
                bad.append((f"{job[0]}/{job[1].name}", error))
                continue
            counts[job[0]] += objects + Counter({"images": 1, "images without objects": int(not objects)})
    for split in SPLITS:
        print(split, dict(sorted(counts[split].items())))
    print(f"dry run: nothing was sent; {len(jobs) - len(bad)} ready, {len(bad)} unusable: {bad[:5]}")
    return len(bad)


def upload(api: ModuleType, project: str, data: Path, jobs: list[Job], log: Path, workers: int) -> int:
    """`api` is roboflow.adapters.rfapi. Returns the number of failed files."""
    lock, failed = threading.Lock(), []

    def send(job: Job) -> None:
        split, f = job
        error, label = "", annotation(data, job)
        for attempt in range(ATTEMPTS):
            try:
                image = api.upload_image(CONFIG.api_key, project, str(f), split=split, batch_name=data.name)
                api.save_annotation(CONFIG.api_key, project, f"{f.stem}.xml", label, image["id"], overwrite=True,
                                    add_to_dataset=True)
            except Exception as e:  # noqa: BLE001  network or rate limit
                error = str(e).replace(CONFIG.api_key or "\0", "***")[:200]
                time.sleep(2 * (attempt + 1))
                continue
            with lock, log.open("a") as out:
                out.write(json.dumps({"file": f"{split}/{f.name}", "id": image["id"]}) + "\n")
            return
        failed.append((f.name, error))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(send, jobs))
    print(f"{len(failed)} failed: {failed[:5]}")
    return len(failed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", help="needed unless --dry-run")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="check every image and label without sending anything")
    a = ap.parse_args(argv)
    if a.dry_run:
        jobs = pending(a.data, set())
        if not jobs:
            ap.error(f"no images in {a.data}")
        return int(dry_run(a.data, jobs, a.workers) > 0)
    if not a.project:
        ap.error("--project is needed to upload")
    from roboflow.adapters import rfapi  # only the real upload needs the package

    log = a.data.parent / f"uploaded_{a.project}.jsonl"
    done = uploaded(log)
    jobs = pending(a.data, done)
    print(f"{len(jobs)} to upload, {len(done)} already there")
    return int(upload(rfapi, a.project, a.data, jobs, log, a.workers) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
