"""Clean hands, from two Roboflow Universe datasets (COCO exports): `faces-e24ww/hands-clfdp` v9 (palms at a webcam) and
`hand-ht3to/multiple-hands-rkr2n` v11 (people with raised hands).

Only the sources' valid and test images are used, because their train exports contain baked augmentation. Splits are
assigned per original image. People are labelled by a pretrained COCO RF-DETR, without the boxes that are really a hand.

    python -m training.prepare_hands         # needs the Inference server
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from itertools import islice
from pathlib import Path

import cv2

from training.yolo import (
    CLEAN_HAND,
    DATA_DIR,
    PERSON,
    SPLITS,
    Box,
    detect_people,
    is_really_a_hand,
    label_lines,
    new_split,
    write_label,
)

IMAGES = {"hands_webcam": {"train": 180, "valid": 40, "test": 52}, "hands_people": {"train": 260, "valid": 40, "test": 60}}
SEED = 20261222


def originals(source: Path) -> list[tuple[Path, list[Box]]]:
    """(image, hand boxes) for one copy of every original image that has hands."""
    out: dict[str, tuple[Path, list[Box]]] = {}
    for split in ("valid", "test"):
        coco = json.loads((source / split / "_annotations.coco.json").read_text())
        hands = defaultdict(list)
        for x in coco["annotations"]:
            hands[x["image_id"]].append(x["bbox"])
        for image in coco["images"]:
            if hands[image["id"]]:
                out.setdefault(image["file_name"].split(".rf.")[0], (source / split / image["file_name"], hands[image["id"]]))
    return [out[k] for k in sorted(out)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, default=DATA_DIR / "sources")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "hands")
    a = ap.parse_args()
    rng = random.Random(SEED)
    folders = {split: new_split(a.out, split) for split in SPLITS}
    for name, counts in IMAGES.items():
        images = originals(a.sources / name)
        rng.shuffle(images)
        remaining = iter(images)
        for split, count in counts.items():
            for path, hands in islice(remaining, count):
                pixels = cv2.imread(str(path))
                people = [p for p in detect_people(pixels) if not any(is_really_a_hand(p, h) for h in hands)]
                stem = f"{name}__{path.name.split('.rf.')[0][:50]}"
                cv2.imwrite(str(folders[split] / "images" / f"{stem}.jpg"), pixels)
                boxes = [(CLEAN_HAND, h) for h in hands] + [(PERSON, p) for p in people]
                height, width = pixels.shape[:2]
                write_label(folders[split], stem, label_lines(boxes, width, height))
        print(f"{name}: {counts}")


if __name__ == "__main__":
    main()
