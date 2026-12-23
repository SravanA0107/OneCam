"""Synthetic white sheets with one to five large Code 128 labels held close to the camera (class id 1).

`generate.py` makes labels of up to 60% of the frame width; these cover 40 to 150%, so they fill the frame and are cut by
its edges. Half of the sheets are square to the camera. A box covers the visible part of the bars and the quiet zone. A
placement that shows only 3 to 25% of a label is drawn again, because it could be neither labelled nor ignored fairly.

    python -m training.barcodes.generate_large      # after generate.py, whose values it excludes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from training.barcodes import generate as gs
from training.barcodes.payloads import RESERVED_PAYLOADS
from training.barcodes.symbology import modules, runs
from training.yolo import BARCODE, DATA_DIR, SPLITS, new_split, write_label

W, H = 1280, 720
IMAGES = {"train": 260, "valid": 40, "test": 60}
SEED = 20261222
MIN_VISIBLE, IGNORE_VISIBLE = 0.25, 0.03


# -- designs --
def make_payloads(seed: int, counts: dict[str, int], exclude: set[str]) -> dict[str, list[tuple[str, str]]]:
    rng = np.random.default_rng([seed, 4242])
    used = set(exclude) | set(RESERVED_PAYLOADS)
    out: dict[str, list] = {}
    for split in SPLITS:
        out[split] = []
        while len(out[split]) < counts[split]:
            prefix, p = gs.random_payload(rng, "code128")
            if p not in used:
                used.add(p)
                out[split].append((str(rng.choice(gs.HEADINGS[prefix])), p))
    return out


def render_sheet(rng, items):
    """White sheet with one label per item. Returns (bgr, [bar quad incl. quiet zone])."""
    m = 5
    mods = [modules("code128", p) for _, p in items]
    code_w = (max(map(len, mods)) + 2 * gs.QUIET) * m
    margin = int(code_w * rng.uniform(0.03, 0.14))
    sw = code_w + 2 * margin
    bar_h = int(code_w * rng.uniform(0.13, 0.30))
    head, text, gap = int(0.055 * sw), int(0.075 * sw), int(sw * rng.uniform(0.01, 0.05))
    cell = head + bar_h + text + int(0.03 * sw)
    content = len(items) * (cell + gap) + gap
    sh = content if rng.random() < 0.35 else max(content, int(sw * rng.choice([0.71, 1.41])))
    base = rng.uniform(238, 256)
    img = np.clip(np.full((sh, sw, 3), base, np.float32) + rng.uniform(-6, 0, 3), 0, 255).astype(np.uint8)
    border = str(rng.choice(["dashed", "solid", "none"]))
    font, centre_head = gs.FONTS[int(rng.integers(len(gs.FONTS)))], rng.random() < 0.3
    ink = [int(rng.integers(0, 45))] * 3
    y0 = gap if rng.random() < 0.6 else max(gap, (sh - content) // 2)
    quads = []
    for (heading, payload), mod in zip(items, mods):
        x, y = margin // 2, y0
        if border == "solid":
            cv2.rectangle(img, (x, y), (sw - x, y + cell), ink, 3)
        elif border == "dashed":
            for xx in range(x, sw - x, 24):
                for yy in (y, y + cell):
                    cv2.line(img, (xx, yy), (min(xx + 12, sw - x), yy), ink, 2)
            for yy in range(y, y + cell, 24):
                for xx in (x, sw - x):
                    cv2.line(img, (xx, yy), (xx, min(yy + 12, y + cell)), ink, 2)
        gs._put_text_fit(img, heading, margin, y + 8, int(0.6 * sw), int(head * 0.8), font, ink, 2, centre_head)
        by = y + head
        bars_w = len(mod) * m
        bx = (sw - bars_w) // 2
        for s, w in runs(mod):
            img[by:by + bar_h, bx + s * m:bx + (s + w) * m] = ink
        q = gs.QUIET * m
        quads.append(np.float32([[bx - q, by], [bx + bars_w + q, by], [bx + bars_w + q, by + bar_h], [bx - q, by + bar_h]]))
        gs._put_text_fit(img, payload, margin, by + bar_h + 6, code_w, int(text * 0.8), font, ink, 2, True)
        y0 += cell + gap
    return img, quads


def text_sheet(rng):
    """Hard negative: a printed white sheet (text, table, form lines) without any barcode."""
    sw, sh = (1000, 1410) if rng.random() < 0.6 else (1200, 800)
    img = np.full((sh, sw, 3), int(rng.integers(238, 256)), np.uint8)
    y, font = 50, gs.FONTS[int(rng.integers(len(gs.FONTS)))]
    while y < sh - 90:
        big = rng.random() < 0.3
        gs._put_text_fit(img, gs._rand_text(rng, int(rng.integers(8, 30))), 60, y, sw - 120, 60 if big else 28, font,
                         thick=3 if big else 1)
        y += 90 if big else 48
        if rng.random() < 0.25:
            cv2.rectangle(img, (50, y), (sw - 50, y + 70), (30, 30, 30), 2)
            for xx in range(50, sw - 50, int(rng.integers(120, 300))):
                cv2.line(img, (xx, y), (xx, y + 70), (30, 30, 30), 2)
            y += 90
    return img, []


# -- geometry --
def visible_box(quad) -> tuple[list[float] | None, float]:
    """(xyxy hull of quad clipped to the frame, visible area fraction)."""
    frame = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    area, poly = cv2.intersectConvexConvex(np.float32(quad), frame)
    frac = float(area) / max(1e-6, abs(cv2.contourArea(np.float32(quad))))
    if poly is None or area <= 0:
        return None, 0.0
    p = poly.reshape(-1, 2)
    (x0, y0), (x1, y1) = p.min(0), p.max(0)
    return [float(x0), float(y0), float(x1), float(y1)], frac


def place(rng, sw, sh, quads, mode, upright=False):
    """Homography sheet->frame plus per-label boxes, or None if this draw has an ambiguous sliver."""
    ax, ay = rng.uniform(-20, 20, 2)
    rz = float(np.clip(rng.normal(0, 9), -20, 20)) + (float(rng.choice([90, 180, 270])) if rng.random() < 0.06 else 0.0)
    if upright:                # sheet square to the camera: the case the first detector misses
        exact = rng.random() < 0.4
        ax, ay, rz = (0.0, 0.0, 0.0) if exact else (rng.uniform(-6, 6), rng.uniform(-6, 6), float(rng.uniform(-2, 2)))
    f = max(sw, sh) * rng.uniform(1.6, 3.5)
    R = gs._rot(ax, ay, rz)
    P = np.array([[-sw / 2, -sh / 2, 0], [sw / 2, -sh / 2, 0], [sw / 2, sh / 2, 0], [-sw / 2, sh / 2, 0]]) @ R.T
    uv = f * P[:, :2] / (f + P[:, 2:3])
    if mode == "fit":          # the whole page roughly fills the frame height
        scale = H * rng.uniform(0.75, 1.15) / np.ptp(uv[:, 1])
    elif mode == "fill":       # one label fills most of the frame
        scale = W * rng.uniform(0.85, 1.25) / np.ptp(uv[:, 0])
    else:                      # sheet covers 40-150 % of the frame width
        scale = W * rng.uniform(0.55 if upright else 0.40, 1.50) / np.ptp(uv[:, 0])
    uv = uv * scale
    span = np.ptp(uv, axis=0)
    slack = np.abs(np.array([W, H]) - span) / 2
    centre = np.array([W, H]) / 2 + rng.uniform(-1, 1, 2) * (slack + np.array([0.12 * W, 0.12 * H]))
    dst = (uv - (uv.max(0) + uv.min(0)) / 2 + centre).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), dst)
    boxes, fracs = [], []
    for q in quads:
        box, frac = visible_box(cv2.perspectiveTransform(q[None], M)[0])
        if frac <= IGNORE_VISIBLE:
            continue
        if frac < MIN_VISIBLE or min(box[2] - box[0], box[3] - box[1]) < 24:
            return None
        boxes.append(box)
        fracs.append(round(frac, 3))
    if quads and not boxes:
        return None
    return M, dst, boxes, fracs, {"rotation_deg": round(rz, 1), "tilt_x_deg": round(ax, 1), "tilt_y_deg": round(ay, 1),
                                  "upright": upright, "sheet_width_frac": round(float(span[0]) / W, 3)}


def light(rng, img):
    """Dim / warm / blurred / noisy webcam conditions. Returns (img, tags)."""
    tags, f = [], img.astype(np.float32)
    r = rng.random()
    if r < 0.25:
        f *= rng.uniform(0.25, 0.6)
        tags.append("dim")
    if rng.random() < 0.3:
        f *= np.array([rng.uniform(0.55, 0.8), rng.uniform(0.82, 0.95), 1.0], np.float32)  # BGR: warm lamp
        tags.append("warm")
    b = rng.random()
    if b < 0.15:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(1.2, 3.0))
        tags.append("blur")
    elif b < 0.25:
        n = int(rng.integers(7, 19))
        k = np.zeros((n, n), np.float32)
        k[n // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1), (n, n))
        f = cv2.filter2D(f, -1, k / k.sum())
        tags.append("motion_blur")
    if rng.random() < 0.25:
        f += rng.standard_normal(f.shape).astype(np.float32) * rng.uniform(8, 18)
        tags.append("noise")
    return np.clip(f, 0, 255).astype(np.uint8), tags


def make_image(rng, pool, negative, bg_files):
    for _ in range(400):
        upright = rng.random() < 0.55
        mode = str(rng.choice(["width", "fit", "fill"], p=[0.6, 0.2, 0.2] if upright else [0.5, 0.25, 0.25]))
        n = 0 if negative else (1 if mode == "fill" else int(rng.integers(2 if upright else 1, 6)))
        if negative:
            sheet, quads, items = *text_sheet(rng), []
        else:
            items = [pool[i] for i in rng.choice(len(pool), n, replace=False)]
            sheet, quads = render_sheet(rng, items)
        sh, sw = sheet.shape[:2]
        for _try in range(25):
            got = place(rng, sw, sh, quads, mode, upright)
            if got:
                break
        if got:
            break
    else:
        raise RuntimeError("no valid placement")
    M, dst, boxes, fracs, geo = got
    if bg_files and rng.random() < 0.45:
        bg, bg_name = gs.real_background(rng, H, W, bg_files)
    else:
        bg, bg_name = gs.procedural_background(rng, H, W)
    k = min(1.0, math.sqrt(abs(cv2.contourArea(dst)) / (sw * sh)) * 1.3)  # pre-shrink: no aliasing
    small = cv2.resize(sheet, (int(sw * k), int(sh * k)), interpolation=cv2.INTER_AREA) if k < 1 else sheet
    Ms = M @ np.diag([sw / small.shape[1], sh / small.shape[0], 1.0])
    warped = cv2.warpPerspective(small, Ms, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpPerspective(np.ones(small.shape[:2], np.float32), Ms, (W, H))
    shadow = cv2.GaussianBlur(cv2.warpAffine(alpha, np.float32([[1, 0, rng.uniform(-9, 9)], [0, 1, rng.uniform(1, 12)]]), (W, H)),
                              (0, 0), rng.uniform(3, 10))
    img = bg.astype(np.float32) * (1 - rng.uniform(0.2, 0.5) * shadow)[..., None]
    img = img * (1 - alpha[..., None]) + warped.astype(np.float32) * alpha[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    if upright and rng.random() < 0.4:  # sharp, evenly lit, high contrast
        img = np.clip(img * rng.uniform(0.75, 1.0) + rng.standard_normal(img.shape) * rng.uniform(0, 3), 0, 255).astype(np.uint8)
        tags = ["clean"]
    else:
        img, tags = light(rng, gs.photometric(rng, img))
    meta = {"negative": negative, "mode": "negative" if negative else mode, "background": bg_name, "conditions": tags,
            "payloads_on_sheet": [p for _, p in items], "boxes_xyxy": [[round(v, 2) for v in b] for b in boxes],
            "visible_frac": fracs, **geo}
    return img, meta


# -- commands --
def split_backgrounds(folder: Path | None) -> dict[str, list[Path]]:
    """Every background photo belongs to one split."""
    out = {s: [] for s in SPLITS}
    for p in sorted(folder.rglob("*")) if folder else []:
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            h = int(hashlib.sha256(p.name.encode() + p.parent.parent.parent.name.encode()).hexdigest(), 16) % 100
            out["train" if h < 70 else "valid" if h < 82 else "test"].append(p)
    return out


def generate(out: Path, sizes: dict[str, int], seed: int = SEED, backgrounds: Path | None = None,
             exclude: set[str] = frozenset(), neg_frac: float = 0.08) -> None:
    photos = split_backgrounds(backgrounds)
    pools = make_payloads(seed, {s: max(8, sizes[s] * 2) for s in SPLITS}, exclude)
    for si, split in enumerate(SPLITS):
        folder, n = new_split(out, split, "meta"), sizes[split]
        negatives = set(np.random.default_rng([seed, si, 7]).choice(n, round(n * neg_frac), replace=False).tolist())
        for i in range(n):
            img, meta = make_image(np.random.default_rng([seed, si, i]), pools[split], i in negatives, photos[split])
            stem = f"large_{split}_{i:04d}"
            cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_label(folder, stem, [
                f"{BARCODE} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
                for x0, y0, x1, y1 in meta["boxes_xyxy"]])
            (folder / "meta" / f"{stem}.json").write_text(json.dumps(meta))
    (out / "split_manifest.json").write_text(json.dumps(
        {"seed": seed, "payloads": {s: [p for _, p in pools[s]] for s in SPLITS}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "barcodes_large")
    ap.add_argument("--small", type=Path, default=DATA_DIR / "barcodes", help="output of generate.py")
    ap.add_argument("--backgrounds", type=Path, default=gs.BACKGROUNDS)
    a = ap.parse_args()
    used = json.loads((a.small / "split_manifest.json").read_text())["payloads"]
    generate(a.out, IMAGES, backgrounds=a.backgrounds, exclude={p for split in used.values() for p in split})
    print(IMAGES)


if __name__ == "__main__":
    main()
