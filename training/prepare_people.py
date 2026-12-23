"""People in warehouses, from Roboflow Universe `uniqueidwarehouse-xcp0o/congestion_detection` v3 (COCO export).

Its labels leave out seated forklift drivers. Boxes that a pretrained COCO RF-DETR finds with high confidence and that do
not repeat a human box are added. Augmented copies ("<name>.rf.<hash>") collapse to one original, and every image stays in
the split of its source.

    python -m training.prepare_people        # needs the Inference server
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2

from training.yolo import DATA_DIR, containment, detect_people, iou, label_lines, new_split, write_label

IMAGES = {"train": 360, "valid": 60, "test": 60}
PERSON_IN_SOURCE = "0"  # "1" is forklift
SEED = 20261222


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=DATA_DIR / "sources" / "warehouse_people")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "people")
    a = ap.parse_args()
    rng = random.Random(SEED)
    for split, count in IMAGES.items():
        coco = json.loads((a.source / split / "_annotations.coco.json").read_text())
        person = {c["id"] for c in coco["categories"] if c["name"] == PERSON_IN_SOURCE}
        people = defaultdict(list)
        for x in coco["annotations"]:
            if x["category_id"] in person:
                people[x["image_id"]].append(x["bbox"])
        originals: dict[str, dict] = {}
        for image in coco["images"]:
            originals.setdefault(image["file_name"].split(".rf.")[0], image)
        chosen = [image for image in originals.values() if people[image["id"]]]
        rng.shuffle(chosen)
        folder, added_total = new_split(a.out, split), 0
        chosen = sorted(chosen[:count], key=lambda image: image["file_name"])
        for image in chosen:
            pixels, human = cv2.imread(str(a.source / split / image["file_name"])), people[image["id"]]
            added = [t for t in detect_people(pixels) if all(iou(t, b) < 0.5 and containment(t, b) < 0.6 for b in human)]
            stem = Path(image["file_name"]).stem.split(".rf.")[0][:60]
            cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), pixels)
            height, width = pixels.shape[:2]
            write_label(folder, stem, label_lines([(0, box) for box in human + added], width, height))
            added_total += len(added)
        print(f"{split}: {len(chosen)} images, {added_total} boxes added by the pretrained model")


if __name__ == "__main__":
    main()
