"""Combine all sources into the dataset that `onecam-v4/1` was trained on.

Input, below $ONECAM_DATA_DIR:
  people, barcodes, barcodes_large, closeups, hands_dirty   YOLO folders that are already split
  real_hands/images, real_hands/photos.json                 Open Images and Wikimedia Commons photos, labelled one by one
                                                            (annotations/hand_photos.json):
      [{"name", "creator", "license", "license_url", "page", "boxes": [[class, left, top, width, height], ...]}, ...]
  real_val/images                                           the reserved photos, only used to remove their near-duplicates

Rules:
  - A photographer belongs to one split, chosen by a hash of the name.
  - Near-duplicates across splits are removed: from training first, then from validation, never from test.
  - Close-ups of single hands are cut from the training photos. They add no pixels that are not in the photo.
  - Painted dirt is thinned out, so that real dirt dominates.

    python -m training.build_dataset --out <folder>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.yolo import (
    BARCODE,
    CLASSES,
    CLEAN_HAND,
    DATA_DIR,
    DIRT_MARK,
    DIRTY_HAND,
    PERSON,
    SPLITS,
    Box,
    is_really_a_hand,
    new_split,
    write_label,
)

CLASS_IDS = {"people": {0: PERSON}, "barcodes": {0: BARCODE}}  # these two folders have a single class
SOURCES = ("people", "barcodes", "barcodes_large", "closeups", "hands_dirty")
REAL = ("dirty_real", "clean_real", "not_hands")
PAINTED_SHARE = 0.4          # of the painted training images
MAX_CLEAN_PHOTOS = 420       # real training photos with only clean hands
CROPS_PER_DIRTY_HAND, CLEAN_CROPS = 3, 320
NEAR_DUPLICATE_BITS = 6      # of 63
MIN_CROP_PX = 140
DARK_SKIN_LIGHTNESS = 42     # CIELAB L*


@dataclass
class Item:
    source: str
    name: str
    split: str
    image: Path
    boxes: list[tuple[int, Box]]  # relative to the image
    window: Box | None = None     # the part of the image to use


# -- reading --
def split_of(creator: str) -> str:
    h = int(hashlib.sha256(f"onecam-v3|{creator.strip().lower()}".encode()).hexdigest(), 16) % 100
    return "test" if h < 20 else "valid" if h < 28 else "train"


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def real_items(folder: Path) -> list[Item]:
    items = []
    for photo in json.loads((folder / "photos.json").read_text(encoding="utf-8")):
        boxes = [(c, box) for c, *box in photo["boxes"]]
        classes = {c for c, _ in boxes}
        source = "dirty_real" if DIRTY_HAND in classes else "clean_real" if CLEAN_HAND in classes else "not_hands"
        items.append(Item(source, photo["name"], split_of(photo["creator"]), folder / "images" / f"{photo['name']}.jpg", boxes))
    return items


def yolo_items(data: Path, source: str) -> list[Item]:
    ids, items = CLASS_IDS.get(source, {}), []
    for split in SPLITS:
        for image in sorted((data / source / split / "images").glob("*.jpg")):
            if split == "train" and "__dirty" in image.stem and int(md5(image.stem), 16) % 100 >= 100 * PAINTED_SHARE:
                continue
            boxes = []
            for line in (data / source / split / "labels" / f"{image.stem}.txt").read_text().splitlines():
                c, x, y, w, h = line.split()
                w, h = float(w), float(h)
                boxes.append((ids.get(int(c), int(c)), [float(x) - w / 2, float(y) - h / 2, w, h]))
            items.append(Item(source, image.stem, split, image, boxes))
    return items


# -- near-duplicates --
def perceptual_hash(image: Path) -> np.ndarray:
    grey = cv2.cvtColor(cv2.imread(str(image), cv2.IMREAD_REDUCED_COLOR_2), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(np.float32(small))[:8, :8].flatten()[1:]
    return np.packbits(np.append(d > np.median(d), False))


def drop_near_duplicates(items: list[Item]) -> list[Item]:
    with ThreadPoolExecutor(8) as pool:
        hashes = np.stack(list(pool.map(lambda x: perceptual_hash(x.image), items)))
    rank, dropped = {"test": 0, "valid": 1, "train": 2}, set()
    for i, a in enumerate(items):
        distance = np.unpackbits(hashes[i + 1:] ^ hashes[i], axis=1).sum(1)
        for j in np.flatnonzero(distance <= NEAR_DUPLICATE_BITS) + i + 1:
            b = items[j]
            same_real_source = a.source == b.source and a.source in REAL
            if a.split == b.split and (a.split == "test" or not same_real_source):
                continue
            if a.source.startswith("barcodes") and b.source.startswith("barcodes"):
                continue  # rendered scenes look alike; their values are split instead
            dropped.add(i if rank[a.split] > rank[b.split] else j)
    return [x for k, x in enumerate(items) if k not in dropped]


# -- balance --
def skin_lightness(hand: np.ndarray) -> float:
    """Median CIELAB L* of skin-coloured pixels; -1 for black-and-white or mostly covered hands."""
    h, w = hand.shape[:2]
    centre = hand[h // 5:h * 4 // 5, w // 5:w * 4 // 5]
    y = cv2.cvtColor(centre, cv2.COLOR_BGR2YCrCb)
    skin = (y[..., 1] > 133) & (y[..., 1] < 180) & (y[..., 2] > 75) & (y[..., 2] < 130)
    lightness = cv2.cvtColor(centre, cv2.COLOR_BGR2LAB)[..., 0] / 2.55
    return float(np.median(lightness[skin])) if skin.mean() > 0.2 else -1.0


def has_dark_skin(item: Item) -> bool:
    image = cv2.imread(str(item.image))
    h, w = image.shape[:2]
    return any(0 < skin_lightness(image[int(y * h):int((y + bh) * h) + 1, int(x * w):int((x + bw) * w) + 1]) < DARK_SKIN_LIGHTNESS
               for c, (x, y, bw, bh) in item.boxes if c == CLEAN_HAND)


def rank_clean_photos(items: list[Item]) -> dict[str, int]:
    """Darker skin first, so that limiting the clean photos does not teach the model that dark skin is dirt."""
    clean = [x for x in items if x.source == "clean_real" and x.split == "train"]
    clean.sort(key=lambda x: (not has_dark_skin(x), md5(x.name)))
    return {x.name: n for n, x in enumerate(clean)}


# -- close-ups --
def hand_crops(boxes: list[tuple[int, Box]], hand: Box, rng: random.Random, n: int) -> list[tuple[Box, list[tuple[int, Box]]]]:
    """Up to n random windows around one hand, with the labels cut to the window.

    A window that shows a small part of another hand or barcode is rejected, because that part would have no label."""
    crops, (hx, hy, hw, hh) = [], hand
    for _ in range(40):
        if len(crops) == n:
            break
        zoom = rng.uniform(1.15, 2.6)
        w, h = min(1, hw * zoom), min(1, hh * zoom)
        x0 = min(max(0, hx + hw / 2 - w * rng.uniform(.35, .65)), 1 - w)
        y0 = min(max(0, hy + hh / 2 - h * rng.uniform(.35, .65)), 1 - h)
        if w * h >= 0.75:
            continue
        labels = labels_in_window(boxes, [x0, y0, w, h])
        hands = [b for c, b in labels or [] if c in (CLEAN_HAND, DIRTY_HAND)]
        if hands:
            crops.append(([x0, y0, w, h], [(c, b) for c, b in labels
                                           if c != PERSON or not any(is_really_a_hand(b, g) for g in hands)]))
    return crops


def labels_in_window(boxes: list[tuple[int, Box]], window: Box) -> list[tuple[int, Box]] | None:
    min_visible = {PERSON: 0.25, DIRT_MARK: 0.4}
    (x0, y0, w, h), labels = window, []
    for c, (bx, by, bw, bh) in boxes:
        ix = max(0, min(bx + bw, x0 + w) - max(bx, x0))
        iy = max(0, min(by + bh, y0 + h) - max(by, y0))
        visible = ix * iy / (bw * bh)
        if c in min_visible:
            keep = visible > min_visible[c]
        elif 0.02 < visible < 0.6:
            return None
        else:
            keep = visible >= 0.6
        if keep:
            labels.append((c, [(max(bx, x0) - x0) / w, (max(by, y0) - y0) / h, ix / w, iy / h]))
    return labels


def add_crops(items: list[Item], rank: dict[str, int]) -> list[Item]:
    crops, clean = [], 0
    photos = [x for x in items if x.split == "train" and x.source in ("dirty_real", "clean_real")]
    for x in sorted(photos, key=lambda x: rank.get(x.name, -1)):
        rng, first = random.Random(x.name), len(crops)
        for c, box in x.boxes:
            if c not in (CLEAN_HAND, DIRTY_HAND) or box[2] * box[3] < 0.03:
                continue
            if c == CLEAN_HAND and x.source == "clean_real" and clean >= CLEAN_CROPS:
                continue
            for window, labels in hand_crops(x.boxes, box, rng, CROPS_PER_DIRTY_HAND if c == DIRTY_HAND else 1):
                crops.append(Item(f"{x.source}_crop", f"{x.name}_c{len(crops) - first}", "train", x.image, labels, window))
                clean += c == CLEAN_HAND
    return items + crops


# -- writing --
def write(items: list[Item], out: Path) -> dict[str, Counter]:
    folders, counts = {split: new_split(out, split) for split in SPLITS}, defaultdict(Counter)
    for item in items:
        stem, folder = f"{item.source}__{item.name}", folders[item.split]
        target = folder / "images" / f"{stem}.jpg"
        if item.window:
            image = cv2.imread(str(item.image))
            h, w = image.shape[:2]
            x, y, bw, bh = item.window
            crop = image[int(y * h):int((y + bh) * h), int(x * w):int((x + bw) * w)]
            if min(crop.shape[:2]) < MIN_CROP_PX:
                continue
            cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
        else:
            shutil.copyfile(item.image, target)
        lines = []
        for c, (x, y, w, h) in item.boxes:
            x0, y0, x1, y1 = max(0, x), max(0, y), min(1, x + w), min(1, y + h)
            if x1 - x0 > 0.002 and y1 - y0 > 0.002:
                lines.append(f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
                counts[item.split][CLASSES[c]] += 1
        write_label(folder, stem, lines)
        counts[item.split]["images"] += 1
    return counts


def build(data: Path, out: Path) -> dict[str, Counter]:
    items = real_items(data / "real_hands") + [x for source in SOURCES for x in yolo_items(data, source)]
    items += [Item("reserved", f.stem, "test", f, []) for f in sorted((data / "real_val" / "images").glob("*.jpg"))]
    items = [x for x in drop_near_duplicates(items) if x.source != "reserved"]
    rank = rank_clean_photos(items)
    items = [x for x in items if rank.get(x.name, 0) < MAX_CLEAN_PHOTOS]
    return write(add_crops(items, rank), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for split, counts in build(a.data, a.out).items():
        print(split, dict(counts))


if __name__ == "__main__":
    main()
