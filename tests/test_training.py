"""The dataset scripts on tiny generated inputs: labels fit the pixels and nothing crosses a split. No server needed."""
import json
import random
from itertools import combinations

import cv2
import numpy as np
import pytest

from training import build_dataset, paint_dirt, upload_dataset
from training.barcodes import generate, generate_large
from training.barcodes.payloads import RESERVED_PAYLOADS
from training.yolo import CLEAN_HAND, DIRT_MARK, DIRTY_HAND, PERSON, SPLITS

W, H = 320, 240
SKIN = (120, 150, 205)


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def rows(label):
    return [(int(c), *map(float, box)) for c, *box in (line.split() for line in label.read_text().splitlines())]


# -- barcodes --
@pytest.fixture(scope="module", params=[generate, generate_large], ids=["small", "large"])
def barcodes(request, tmp_path_factory):
    out, sizes = tmp_path_factory.mktemp("barcodes") / "a", {"train": 8, "valid": 2, "test": 2}
    request.param.generate(out, sizes, seed=7, neg_frac=0.25)
    return request.param, out, sizes


def test_barcode_values_belong_to_one_split_and_are_never_printed_ones(barcodes):
    _, out, _ = barcodes
    values = json.loads((out / "split_manifest.json").read_text())["payloads"]
    assert not any(set(values[a]) & set(values[b]) for a, b in combinations(SPLITS, 2))
    assert not RESERVED_PAYLOADS & {v for split in SPLITS for v in values[split]}
    for split in SPLITS:
        for meta in map(json.loads, (p.read_text() for p in (out / split / "meta").glob("*.json"))):
            used = meta.get("payloads_on_sheet") or [o["payload"] for o in meta.get("objects", [])]
            assert set(used) <= set(values[split])


def test_barcode_boxes_lie_in_the_image_and_look_alikes_have_none(barcodes):
    module, out, sizes = barcodes
    for split, n in sizes.items():
        images = sorted((out / split / "images").glob("*.jpg"))
        assert len(images) == n
        for image in images:
            boxes = rows(out / split / "labels" / f"{image.stem}.txt")
            meta = json.loads((out / split / "meta" / f"{image.stem}.json").read_text())
            assert meta["negative"] == (not boxes)
            for c, x, y, w, h in boxes:
                assert c == (0 if module is generate else 1) and w > 0 and h > 0
                assert min(x - w / 2, y - h / 2) >= -1e-5 and max(x + w / 2, y + h / 2) <= 1 + 1e-5


def test_barcode_images_are_reproducible(barcodes, tmp_path):
    module, out, sizes = barcodes
    module.generate(tmp_path / "same", sizes, seed=7, neg_frac=0.25)
    assert files(tmp_path / "same") == files(out)


def test_a_cut_label_is_boxed_by_its_visible_part():
    box, visible = generate_large.visible_box(np.float32([[-100, 200], [0, 300], [50, 250], [-50, 150]]))
    assert box[0] == 0 and box[1] > 151 and visible < 0.5
    assert generate_large.visible_box(np.float32([[-90, 10], [-10, 10], [-10, 50], [-90, 50]]))[1] == 0


# -- painted dirt --
def drawn_hand(rng, cx, cy, scale=1.4):
    """(image, hand mask, box): a palm with fingers in skin colour on a green background."""
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (cx, cy), (int(30 * scale), int(35 * scale)), 0, 0, 360, 1, -1)
    for k, dx in enumerate((-24, -11, 2, 15)):
        x = cx + int(dx * scale)
        cv2.rectangle(mask, (x, cy - int((60 + 6 * (k % 2)) * scale)), (x + int(9 * scale), cy - int(20 * scale)), 1, -1)
    background = np.clip(rng.normal((90, 120, 70), 12, (H, W, 3)), 0, 255)
    skin = np.clip((np.array(SKIN) + rng.normal(0, 5, (H, W, 3))) * np.linspace(0.85, 1.05, W)[None, :, None], 0, 255)
    ys, xs = np.nonzero(mask)
    image = np.where(mask[..., None] > 0, skin, background).astype(np.uint8)
    return image, mask, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def test_dirt_stays_on_the_skin_and_is_visible_in_its_box():
    p = paint_dirt.Params()
    for seed in range(4):
        image, mask, box = drawn_hand(np.random.default_rng(seed), 160, 140)
        before = image.copy()
        marks = paint_dirt.paint_hand(image, box, np.random.default_rng(seed), p, np.zeros_like(mask, bool)[
            box[1]:box[3], box[0]:box[2]])
        changed = np.abs(image.astype(int) - before).max(-1)
        assert marks and changed[cv2.dilate(mask, np.ones((3, 3), np.uint8)) == 0].max() == 0
        for m in marks:
            x1, y1, x2, y2 = m.box
            assert min(x2 - x1, y2 - y1) >= p.min_mark_px and m.delta_e >= p.min_delta_e
            assert box[0] <= x1 < x2 <= box[2] and box[1] <= y1 < y2 <= box[3]


def test_a_wall_in_skin_colour_makes_the_hand_unusable():
    rng = np.random.default_rng(3)
    image, mask, box = drawn_hand(rng, 160, 140, 1.0)
    assert paint_dirt.hand_usable(image, box, paint_dirt.Params())
    wall = np.clip(np.array(SKIN) * 1.05 + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
    assert not paint_dirt.hand_usable(np.where(mask[..., None] > 0, image, wall), box, paint_dirt.Params())


def test_painted_images_keep_their_split_and_labels(tmp_path):
    rng, source = np.random.default_rng(0), tmp_path / "hands"
    for split in SPLITS:
        for folder in ("images", "labels"):
            (source / split / folder).mkdir(parents=True)
        for i in range(2):
            image, _, box = drawn_hand(rng, 150 + 10 * i, 140)
            cv2.imwrite(str(source / split / "images" / f"{split}{i}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
            (source / split / "labels" / f"{split}{i}.txt").write_text(paint_dirt.yolo_line(CLEAN_HAND, box, W, H) + "\n")
    counts = paint_dirt.run(source, tmp_path / "a", seed=7, dirty_share=1, negative_share=1)
    paint_dirt.run(source, tmp_path / "b", seed=7, dirty_share=1, negative_share=1)
    assert files(tmp_path / "a") == files(tmp_path / "b") and sum(n["dirty"] for n in counts.values()) >= 4
    for split in SPLITS:
        for label in (tmp_path / "a" / split / "labels").glob("*.txt"):
            name, _, variant = label.stem.partition("__")
            (_, *hand), = rows(source / split / "labels" / f"{name}.txt")
            (c, *same), *marks = rows(label)
            assert same == hand and c == (DIRTY_HAND if variant == "dirty" else CLEAN_HAND)
            assert bool(marks) == (variant == "dirty") and all(m[0] == DIRT_MARK for m in marks)


# -- assembling --
def test_crops_keep_the_hand_with_its_dirt_and_never_half_of_another_hand():
    hand, other = [.30, .4, .2, .2], [.52, .4, .2, .2]
    boxes = [(DIRTY_HAND, hand), (DIRT_MARK, [.35, .45, .05, .05]), (CLEAN_HAND, other), (PERSON, [.1, .1, .8, .9])]
    crops = build_dataset.hand_crops(boxes, hand, random.Random(1), 5)
    assert crops
    for (x, _, w, _), labels in crops:
        classes = [c for c, _ in labels]
        assert DIRTY_HAND in classes
        assert all(-1e-9 <= v <= 1 + 1e-9 for _, b in labels for v in (*b, b[0] + b[2], b[1] + b[3]))
        visible = max(0, min(other[0] + other[2], x + w) - max(other[0], x)) / other[2]
        assert visible <= 0.02 or CLEAN_HAND in classes


def test_a_photographer_belongs_to_one_split():
    assert build_dataset.split_of("Jane Doe") == build_dataset.split_of("  jane doe ")
    assert {build_dataset.split_of(f"creator {i}") for i in range(100)} == set(SPLITS)


def test_a_near_duplicate_of_a_test_photo_leaves_training(tmp_path):
    rng = np.random.default_rng(0)
    photo, other = (cv2.resize(rng.integers(0, 255, (9, 12, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
                    for _ in range(2))
    darker, items = cv2.convertScaleAbs(photo, alpha=0.9), []
    for name, split, image in (("a", "train", photo), ("b", "test", darker), ("c", "train", other)):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), image)
        items.append(build_dataset.Item("clean_real", name, split, tmp_path / f"{name}.jpg", []))
    assert [x.name for x in build_dataset.drop_near_duplicates(items)] == ["b", "c"]


def test_an_image_without_objects_becomes_an_explicit_null_annotation():
    assert "<object>" not in upload_dataset.voc("a.jpg", 100, 50, [])
    assert "<name>dirty_hand</name><bndbox><xmin>40.0</xmin><ymin>20.0</ymin><xmax>60.0</xmax><ymax>30.0</ymax>" in \
        upload_dataset.voc("a.jpg", 100, 50, ["3 0.5 0.5 0.2 0.2"])
