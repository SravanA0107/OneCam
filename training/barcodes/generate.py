"""Synthetic barcode labels on procedural textures and photos: small to medium labels at camera-like angles.

A design (value, symbology, layout) belongs to one split before any image is made, and the printed values are excluded.
Boxes cover the bars and the quiet zone. A fifth of the images has only look-alikes: stripes, rulers, text, vents.
The background photos are the non-PCB part of VisA; without them only procedural backgrounds are used.

    python -m training.barcodes.generate
"""
from __future__ import annotations

import argparse
import json
import math
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from training.barcodes.payloads import RESERVED_PAYLOADS
from training.barcodes.symbology import decoded_text, modules, runs
from training.yolo import DATA_DIR, SPLITS, new_split, write_label

BACKGROUNDS = DATA_DIR / "backgrounds" / "VisA-other"
IMAGES = {"train": 450, "valid": 90, "test": 90}
SEED = 1337
QUIET = 10           # quiet-zone modules each side (included in the box)
MODULE_PX = 4        # label raster resolution
SYMBOLOGY_P = {"code128": 0.75, "ean13": 0.15, "code39": 0.10}
HEADINGS = {
    "SKU": ["SKU", "ITEM NO.", "PART / SKU"], "PALLET": ["PALLET ID", "SSCC / PALLET", "PALLET"],
    "LOT": ["LOT NUMBER", "BATCH / LOT", "LOT"], "ORDER": ["ORDER", "ORDER NO.", "PICK ORDER"],
    "ASSET": ["ASSET TAG", "ASSET", "EQUIPMENT ID"], "BIN": ["BIN LOCATION", "BIN", "RACK / BIN"],
    "SN": ["SERIAL NO.", "S/N", "SERIAL"], "EAN": ["PRODUCT", "EAN-13", "RETAIL ITEM"],
}
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_COMPLEX]


# -- designs --
def _digits(rng, n):
    return "".join(rng.choice(list(string.digits), n))


def _letters(rng, n):
    return "".join(rng.choice(list(string.ascii_uppercase), n))


def random_payload(rng, symbology):
    if symbology == "ean13":
        return "EAN", decoded_text("ean13", _digits(rng, 12))
    prefix = rng.choice(["SKU", "PALLET", "LOT", "ORDER", "ASSET", "BIN", "SN"])
    if prefix == "SKU":
        p = f"SKU-{_digits(rng, rng.integers(4, 7))}" if rng.random() < 0.6 else \
            f"SKU-{_letters(rng, 2)}{_digits(rng, rng.integers(3, 6))}"
    elif prefix == "PALLET":
        p = f"PALLET-{_digits(rng, rng.integers(5, 9))}"
    elif prefix == "LOT":
        p = (f"LOT-20{rng.integers(24, 29)}{rng.integers(1, 13):02d}{rng.integers(1, 29):02d}"
             if rng.random() < 0.5 else f"LOT-{_letters(rng, 1)}{_digits(rng, rng.integers(4, 7))}")
    elif prefix == "ORDER":
        p = f"ORDER-{_digits(rng, rng.integers(5, 8))}"
    elif prefix == "ASSET":
        p = f"ASSET-{_letters(rng, 2)}-{_digits(rng, 3)}"
    elif prefix == "BIN":
        p = f"BIN-{_letters(rng, 1)}{_digits(rng, 2)}-{_digits(rng, 2)}"
    else:
        alnum = list(string.ascii_uppercase + string.digits)
        p = "SN-" + "".join(rng.choice(alnum, rng.integers(6, 11)))
    if symbology == "code39" and len(p) > 12:
        p = p[:12].rstrip("-")
    return prefix, p


def make_designs(seed, counts):
    """Create designs and assign each to exactly one split (before augmentation)."""
    rng = np.random.default_rng([seed, 999])
    used = set()
    out = {}
    did = 0
    for split in SPLITS:
        designs = []
        while len(designs) < counts[split]:
            sym = rng.choice(list(SYMBOLOGY_P), p=list(SYMBOLOGY_P.values()))
            prefix, payload = random_payload(rng, sym)
            if payload in used or payload in RESERVED_PAYLOADS:
                continue
            used.add(payload)
            designs.append({
                "design_id": f"D{did:05d}", "payload": payload, "symbology": str(sym),
                "heading": str(rng.choice(HEADINGS[prefix])),
                "bar_h_ratio": float(rng.uniform(0.45, 0.75) if sym == "ean13" else rng.uniform(0.18, 0.42)),
                "border": int(rng.choice([0, 1, 2, 3], p=[0.25, 0.25, 0.3, 0.2])),
                "font": int(rng.integers(len(FONTS))),
                "stock": [int(v) for v in rng.integers(228, 256, 3)] if rng.random() < 0.8
                else [int(v) for v in rng.choice([[200, 240, 250], [235, 245, 210], [250, 230, 230]])],
                "extra_lines": [f"QTY: {rng.integers(1, 500)}", f"{_letters(rng, 1)}{_digits(rng, 2)} ZONE",
                                f"DATE 20{rng.integers(24, 29)}-{rng.integers(1, 13):02d}"][: int(rng.integers(0, 3))],
                "split": split,
            })
            did += 1
        out[split] = designs
    return out


def _put_text_fit(img, text, x, y, max_w, max_h, font, color=(0, 0, 0), thick=1, center=False):
    scale = 4.0
    while scale > 0.2:
        (tw, th), base = cv2.getTextSize(text, font, scale, thick)
        if tw <= max_w and th + base <= max_h:
            break
        scale *= 0.9
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    if center:
        x = x + (max_w - tw) // 2
    cv2.putText(img, text, (int(x), int(y + th)), font, scale, color, thick, cv2.LINE_AA)
    return th + base


def render_label(d):
    """Render a label raster for a design. Returns (rgb uint8, bar quad 4x2 incl. quiet zone)."""
    mods = modules(d["symbology"], d["payload"])
    m = MODULE_PX
    bars_w = len(mods) * m
    code_w = bars_w + 2 * QUIET * m
    bar_h = int(bars_w * d["bar_h_ratio"])
    pad = int(0.06 * code_w)
    W = code_w + 2 * pad
    head_h = int(0.11 * W) if d["heading"] else 0
    hr_h = int(0.07 * W)
    extra_h = int(0.055 * W) * len(d["extra_lines"])
    H = pad + head_h + pad // 2 + bar_h + pad // 3 + hr_h + extra_h + pad
    img = np.empty((H, W, 3), np.uint8)
    img[:] = d["stock"]
    font = FONTS[d["font"]]
    y = pad
    if d["heading"]:
        _put_text_fit(img, d["heading"], pad, y, int(0.6 * W), int(head_h * 0.7), font, thick=2)
        cv2.line(img, (pad // 2, y + head_h), (W - pad // 2, y + head_h), (0, 0, 0), max(1, m // 2))
        y += head_h + pad // 2
    x0 = pad + QUIET * m
    for s, w in runs(mods):
        img[y:y + bar_h, x0 + s * m:x0 + (s + w) * m] = 0
    quad = np.float32([[pad, y], [pad + code_w, y], [pad + code_w, y + bar_h], [pad, y + bar_h]])
    y += bar_h + pad // 3
    _put_text_fit(img, d["payload"], pad, y, code_w, hr_h, font, thick=2, center=True)
    y += hr_h
    for line in d["extra_lines"]:
        _put_text_fit(img, line, pad, y, int(0.5 * W), int(0.045 * W), font)
        y += int(0.055 * W)
    if d["border"]:
        t = d["border"] * m
        cv2.rectangle(img, (t // 2, t // 2), (W - 1 - t // 2, H - 1 - t // 2), (0, 0, 0), t)
    return img, quad


# -- backgrounds --
def _lowfreq(rng, H, W, octaves=4, base=4):
    acc = np.zeros((H, W), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = base * 2 ** o
        g = rng.standard_normal((s, max(2, int(s * W / H)))).astype(np.float32)
        acc += amp * cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    return acc / tot


def procedural_background(rng, H, W):
    kind = str(rng.choice(["cardboard", "corrugated", "metal", "painted", "wood", "concrete"]))
    n = _lowfreq(rng, H, W)
    fine = rng.standard_normal((H, W)).astype(np.float32)
    if kind in ("cardboard", "corrugated"):
        base = np.array([rng.uniform(85, 120), rng.uniform(135, 165), rng.uniform(170, 205)], np.float32)  # BGR
        img = base + 18 * n[..., None] + 6 * fine[..., None]
        if kind == "corrugated":
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            a = rng.uniform(0, np.pi)
            period = rng.uniform(14, 40)
            img *= (1 + 0.12 * np.sin(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / period))[..., None]
        for _ in range(int(rng.integers(50, 200))):  # fibres
            x, y = rng.integers(0, W), rng.integers(0, H)
            ang = rng.uniform(0, np.pi)
            L = rng.integers(5, 25)
            c = base * rng.uniform(0.75, 0.95)
            cv2.line(img, (int(x), int(y)), (int(x + L * np.cos(ang)), int(y + L * np.sin(ang))), c.tolist(), 1)
    elif kind == "metal":
        g = rng.uniform(110, 200)
        brushed = cv2.blur(rng.standard_normal((H, W)).astype(np.float32), (int(rng.integers(25, 80)), 1))
        img = (g + 25 * brushed * 4 + 20 * n)[..., None].repeat(3, 2)
        img += np.array(rng.uniform(-8, 8, 3), np.float32)
        if rng.random() < 0.5:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(0, 180), 1.5)
            img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    elif kind == "painted":
        palette = [[0, 200, 250], [180, 110, 30], [60, 140, 60], [130, 130, 130], [0, 120, 240],
                   [40, 40, 40], [200, 200, 200], [30, 30, 170]]
        base = np.array(palette[rng.integers(len(palette))], np.float32) * rng.uniform(0.8, 1.1)
        img = base + 15 * n[..., None] + 4 * fine[..., None]
        for _ in range(int(rng.integers(0, 15))):  # scratches / wear
            x, y = rng.integers(0, W), rng.integers(0, H)
            cv2.line(img, (int(x), int(y)), (int(x + rng.integers(-80, 80)), int(y + rng.integers(-20, 20))),
                     (base * rng.uniform(0.5, 1.3)).tolist(), 1)
    elif kind == "wood":
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        warp = 40 * _lowfreq(rng, H, W, 3, 2)
        rings = np.sin((yy + warp) / rng.uniform(6, 18)) * 0.5 + 0.5
        base = np.array([rng.uniform(60, 100), rng.uniform(110, 150), rng.uniform(160, 200)], np.float32)
        img = base * (0.75 + 0.3 * rings[..., None]) + 5 * fine[..., None]
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img.transpose(1, 0, 2))
            img = cv2.resize(img, (W, H))
    else:  # concrete
        g = rng.uniform(110, 180)
        img = (g + 25 * n + 10 * _lowfreq(rng, H, W, 3, 32) + 8 * fine)[..., None].repeat(3, 2)
        for _ in range(int(rng.integers(100, 600))):
            cv2.circle(img, (int(rng.integers(0, W)), int(rng.integers(0, H))), int(rng.integers(1, 3)),
                       [g * 0.5] * 3, -1)
    return np.clip(img, 0, 255).astype(np.uint8), kind


def real_background(rng, H, W, files):
    f = files[int(rng.integers(len(files)))]
    im = cv2.imread(str(f), cv2.IMREAD_REDUCED_COLOR_2)
    h, w = im.shape[:2]
    s = max(H / h, W / w) * rng.uniform(1.0, 1.6)
    im = cv2.resize(im, (int(w * s) + 1, int(h * s) + 1), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y = int(rng.integers(0, im.shape[0] - H + 1))
    x = int(rng.integers(0, im.shape[1] - W + 1))
    im = im[y:y + H, x:x + W]
    if rng.random() < 0.5:
        im = im[:, ::-1]
    return np.ascontiguousarray(im), f"visa:{Path(f).parent.parent.name}/{Path(f).parent.name}/{Path(f).name}"


# -- distractors --
def _rand_text(rng, n):
    return "".join(rng.choice(list(string.ascii_uppercase + string.digits + " -:/"), n)).strip() or "A"


def distractor_patch(rng, kind):
    """Barcode-LIKE but not a barcode. Returns (bgr patch, kind)."""
    if kind == "text_block":  # label / sticker with text only
        w, h = int(rng.integers(260, 520)), int(rng.integers(120, 300))
        p = np.full((h, w, 3), rng.integers(225, 256), np.uint8)
        y = 10
        while y < h - 25:
            lh = _put_text_fit(p, _rand_text(rng, int(rng.integers(6, 22))), 12, y, w - 24, int(rng.integers(16, 34)),
                               FONTS[int(rng.integers(len(FONTS)))], thick=int(rng.integers(1, 3)))
            y += lh + int(rng.integers(6, 16))
        if rng.random() < 0.6:
            cv2.rectangle(p, (1, 1), (w - 2, h - 2), (0, 0, 0), int(rng.integers(1, 5)))
        return p
    if kind == "stripes":  # regular (periodic) parallel bars
        w, h = int(rng.integers(150, 500)), int(rng.integers(60, 250))
        p = np.full((h, w, 3), rng.integers(180, 256), np.uint8)
        bw = int(rng.integers(3, 16))           # strictly periodic: one bar width, one gap width
        gap = int(bw * rng.uniform(0.8, 2.0))
        ink = [int(rng.integers(0, 70))] * 3
        for x in range(0, w, bw + gap):
            cv2.rectangle(p, (x, 0), (x + bw - 1, h), ink, -1)
        return p
    if kind == "zebra":  # hazard tape
        w, h = int(rng.integers(250, 700)), int(rng.integers(40, 140))
        c1 = [0, 210, 250] if rng.random() < 0.7 else [255, 255, 255]
        c2 = [20, 20, 20] if rng.random() < 0.7 else [30, 30, 200]
        p = np.empty((h, w, 3), np.uint8)
        p[:] = c1
        per = int(rng.integers(20, 60))
        for x in range(-h, w + h, per * 2):
            pts = np.array([[x, h], [x + per, h], [x + per + h, 0], [x + h, 0]], np.int32)
            cv2.fillConvexPoly(p, pts, c2)
        return p
    if kind == "grille":  # vent slots
        w, h = int(rng.integers(200, 500)), int(rng.integers(100, 300))
        g = int(rng.integers(120, 210))
        p = np.full((h, w, 3), g, np.uint8)
        per = int(rng.integers(12, 30))
        for x in range(per // 2, w - per // 2, per):
            cv2.rectangle(p, (x, 10), (x + per // 2, h - 10), [int(g * 0.2)] * 3, -1)
        return p
    if kind == "ruler":
        w, h = int(rng.integers(300, 700)), int(rng.integers(40, 90))
        p = np.full((h, w, 3), [int(v) for v in rng.choice([[230, 230, 230], [0, 215, 250], [200, 200, 180]])], np.uint8)
        step = int(rng.integers(5, 12))
        for i, x in enumerate(range(5, w - 5, step)):
            L = h // 2 if i % 10 == 0 else (h // 3 if i % 5 == 0 else h // 5)
            cv2.line(p, (x, 0), (x, L), (0, 0, 0), 1)
            if i % 10 == 0:
                cv2.putText(p, str(i // 10), (x + 2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        return p
    if kind == "keyboard":
        cols, rows = int(rng.integers(8, 15)), int(rng.integers(3, 6))
        k = int(rng.integers(22, 40))
        w, h = cols * k + 10, rows * k + 10
        p = np.full((h, w, 3), int(rng.integers(20, 70)), np.uint8)
        for r in range(rows):
            for c in range(cols):
                x, y = 5 + c * k, 5 + r * k
                cv2.rectangle(p, (x + 2, y + 2), (x + k - 2, y + k - 2), [int(rng.integers(170, 230))] * 3, -1)
                cv2.putText(p, str(rng.choice(list(string.ascii_uppercase))), (x + k // 4, y + 3 * k // 4),
                            cv2.FONT_HERSHEY_SIMPLEX, k / 60, (20, 20, 20), 1)
        return p
    # qr_like: 2-D random module noise
    n = int(rng.integers(15, 35))
    mpx = int(rng.integers(4, 9))
    grid = (rng.random((n, n)) < 0.5).astype(np.uint8)
    p = cv2.resize((255 - grid * 255), (n * mpx, n * mpx), interpolation=cv2.INTER_NEAREST)
    p = cv2.copyMakeBorder(p, 3 * mpx, 3 * mpx, 3 * mpx, 3 * mpx, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)


DISTRACTORS = ["text_block", "stripes", "zebra", "grille", "ruler", "keyboard", "qr_like"]


def paste_distractor(rng, img, kind):
    H, W = img.shape[:2]
    p = distractor_patch(rng, kind)
    s = rng.uniform(0.5, 1.3)
    p = cv2.resize(p, (max(8, int(p.shape[1] * s)), max(8, int(p.shape[0] * s))), interpolation=cv2.INTER_AREA)
    h, w = p.shape[:2]
    ang = rng.uniform(-30, 30) if rng.random() < 0.6 else rng.uniform(0, 360)
    cx, cy = rng.uniform(0.1, 0.9) * W, rng.uniform(0.1, 0.9) * H
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[:, 2] += [cx - w / 2, cy - h / 2]
    warped = cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones((h, w), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    return (img * (1 - mask) + warped * mask).astype(np.uint8)


# -- geometry --
def _rot(ax, ay, az):
    ax, ay, az = map(math.radians, (ax, ay, az))
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def project_label(rng, w, h, target_w):
    """Return projected label corners (4x2, unit-free) and the sampled angles."""
    rz = rng.uniform(-30, 30) if rng.random() < 0.65 else rng.uniform(0, 360)
    ax, ay = rng.uniform(-25, 25), rng.uniform(-25, 25)
    R = _rot(ax, ay, rz)
    f = max(w, h) * rng.uniform(1.5, 3.5)
    P = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]]) @ R.T
    uv = f * P[:, :2] / (f + P[:, 2:3])
    s = target_w / w
    return (uv * s).astype(np.float32), {"rotation_deg": round(rz % 360, 1), "tilt_x_deg": round(ax, 1),
                                         "tilt_y_deg": round(ay, 1)}


# -- photometric --
def photometric(rng, img):
    H, W = img.shape[:2]
    f = img.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if rng.random() < 0.7:  # lighting gradient
        a = rng.uniform(0, 2 * np.pi)
        t = ((xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)) / max(W, H) + 0.5
        lo, hi = rng.uniform(0.6, 0.95), rng.uniform(1.0, 1.2)
        f *= (lo + (hi - lo) * t)[..., None]
    if rng.random() < 0.35:  # cast shadow
        pts = np.stack([rng.uniform(-0.2, 1.2, 5) * W, rng.uniform(-0.2, 1.2, 5) * H], 1).astype(np.int32)
        m = np.zeros((H, W), np.float32)
        cv2.fillPoly(m, [cv2.convexHull(pts)], 1.0)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(5, 30))
        f *= (1 - rng.uniform(0.15, 0.45) * m)[..., None]
    f = f * rng.uniform(0.75, 1.25) + rng.uniform(-30, 30)  # contrast / brightness
    f *= rng.uniform(0.92, 1.08, 3)  # white balance
    f = 255 * (np.clip(f, 0, 255) / 255) ** rng.uniform(0.7, 1.5)  # gamma
    if rng.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.3))
    elif rng.random() < 0.15:
        L = int(rng.integers(3, 8))
        k = np.zeros((L, L), np.float32)
        k[L // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1), (L, L))
        f = cv2.filter2D(f, -1, k / k.sum())
    f += rng.standard_normal(f.shape).astype(np.float32) * rng.uniform(1, 8)
    return np.clip(f, 0, 255).astype(np.uint8)


# -- image synthesis --
def safe_read(img):
    """zxing-cpp read; returns None if the decoder raises (seen on some random 2-D noise)."""
    try:
        return [r.text for r in zxingcpp.read_barcodes(img)]
    except ValueError:
        return None


def _crop(img, box):
    x0, y0, x1, y1 = box
    pw, ph = 0.04 * (x1 - x0), 0.04 * (y1 - y0)
    H, W = img.shape[:2]
    return img[max(0, int(y0 - ph)):min(H, int(y1 + ph) + 1), max(0, int(x0 - pw)):min(W, int(x1 + pw) + 1)]


def decode_crop(img, box) -> list[str]:
    """What a reference decoder reads in the box."""
    crop = _crop(img, box)
    return (safe_read(crop) or []) if min(crop.shape[:2]) >= 4 else []


def synth_image(rng, designs, negative, bg_files, real_bg_p):
    W, H = (1280, 720) if rng.random() < 0.7 else (1024, 768)
    if bg_files and rng.random() < real_bg_p:
        img, bg = real_background(rng, H, W, bg_files)
    else:
        img, bg = procedural_background(rng, H, W)
    n_dis = int(rng.integers(1, 5)) if negative else (int(rng.integers(1, 3)) if rng.random() < 0.35 else 0)
    dis = [str(rng.choice(DISTRACTORS)) for _ in range(n_dis)]
    for k in dis:
        img = paste_distractor(rng, img, k)

    objects, quads = [], []
    occupied = np.zeros((H, W), np.uint8)
    n_labels = 0 if negative else int(rng.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1]))
    max_frac = 0.60 if n_labels <= 1 else 0.60 / math.sqrt(n_labels) * 1.2
    for _ in range(n_labels):
        d = designs[int(rng.integers(len(designs)))]
        label, bar_quad = render_label(d)
        lh, lw = label.shape[:2]
        placed = False
        for attempt in range(40):
            hi = max(0.081, max_frac * 0.97 ** attempt)
            # mixture: log-uniform (many small/far labels) + uniform (camera-demo distances)
            frac = math.exp(rng.uniform(math.log(0.08), math.log(hi))) if rng.random() < 0.5 \
                else rng.uniform(min(0.15, hi * 0.9), hi)
            dst, angles = project_label(rng, lw, lh, frac * W)
            mn, mx = dst.min(0), dst.max(0)
            if mx[0] - mn[0] > W - 8 or mx[1] - mn[1] > H - 8:
                continue
            off = np.array([rng.uniform(4 - mn[0], W - 4 - mx[0]), rng.uniform(4 - mn[1], H - 4 - mx[1])], np.float32)
            dst = dst + off
            m = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(m, dst.astype(np.int32), 1)
            if (cv2.dilate(m, np.ones((9, 9), np.uint8)) & occupied).any():
                continue
            placed = True
            break
        if not placed:
            continue
        occupied |= m
        src = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
        k = min(1.0, math.sqrt(cv2.contourArea(dst) / (lw * lh)) * 1.3)
        lab_s = cv2.resize(label, (max(2, int(lw * k)), max(2, int(lh * k))), interpolation=cv2.INTER_AREA) if k < 1 else label
        sh, sw = lab_s.shape[:2]
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), dst)
        warped = cv2.warpPerspective(lab_s, Hm, (W, H), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(np.ones((sh, sw), np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)
        # soft drop shadow
        shift = np.float32([[1, 0, rng.uniform(-6, 6)], [0, 1, rng.uniform(1, 8)]])
        shadow = cv2.GaussianBlur(cv2.warpAffine(alpha, shift, (W, H)), (0, 0), rng.uniform(2, 6))
        f = img.astype(np.float32) * (1 - rng.uniform(0.2, 0.5) * shadow)[..., None]
        shade = rng.uniform(0.85, 1.05)
        img = (f * (1 - alpha[..., None]) + warped.astype(np.float32) * shade * alpha[..., None])
        img = np.clip(img, 0, 255).astype(np.uint8)
        H0 = cv2.getPerspectiveTransform(src, dst)
        bq = cv2.perspectiveTransform(bar_quad[None], H0)[0]
        quads.append(bq)
        objects.append({"design_id": d["design_id"], "payload": d["payload"], "symbology": d["symbology"],
                        "label_width_frac": round(frac, 3), **angles})

    # partial occlusion (<= 15% of any barcode region)
    if objects and rng.random() < 0.25:
        for _ in range(10):
            j = int(rng.integers(len(quads)))
            q = quads[j]
            occ = np.zeros((H, W), np.uint8)
            c = q[int(rng.integers(4))] + rng.uniform(-0.15, 0.15, 2) * (q.max(0) - q.min(0))
            r = rng.uniform(0.08, 0.3) * np.linalg.norm(q[1] - q[0])
            shape = rng.choice(["finger", "tape", "blob"])
            if shape == "finger":
                cv2.ellipse(occ, (int(c[0]), int(c[1])), (int(r * 0.45), int(r * 1.4)), rng.uniform(0, 180), 0, 360, 1, -1)
                color = [rng.uniform(70, 140), rng.uniform(110, 170), rng.uniform(170, 230)]
            elif shape == "tape":
                cv2.ellipse(occ, (int(c[0]), int(c[1])), (int(r * 2), int(r * 0.35)), rng.uniform(0, 180), 0, 360, 1, -1)
                color = list(rng.uniform(40, 230, 3))
            else:
                pts = (c + rng.standard_normal((7, 2)) * r * 0.6).astype(np.int32)
                cv2.fillConvexPoly(occ, cv2.convexHull(pts), 1)
                color = [rng.uniform(20, 90)] * 3
            fracs = []
            for qq in quads:
                qm = np.zeros((H, W), np.uint8)
                cv2.fillConvexPoly(qm, qq.astype(np.int32), 1)
                fracs.append((qm & occ).sum() / max(1, qm.sum()))
            if max(fracs) <= 0.15 and fracs[j] >= 0.02:
                img[occ.astype(bool)] = np.array(color, np.uint8)
                for o, fr in zip(objects, fracs):
                    o["occluded_frac"] = round(float(fr), 3)
                break

    img = photometric(rng, img)
    q = int(rng.integers(40, 96))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

    for o, bq in zip(objects, quads):
        x0, y0 = np.clip(bq.min(0), 0, [W - 1, H - 1])
        x1, y1 = np.clip(bq.max(0), 0, [W - 1, H - 1])
        o["bbox_xyxy"] = [round(float(v), 2) for v in (x0, y0, x1, y1)]
        o.setdefault("occluded_frac", 0.0)
        o["decodable"] = decoded_text(o["symbology"], o["payload"]) in decode_crop(img, o["bbox_xyxy"])
    # sanity: nothing decodable that is not a labelled barcode (distractors must not be barcodes)
    expected = {decoded_text(o["symbology"], o["payload"]) for o in objects}
    found = safe_read(img)
    stray = ["<decoder error>"] if found is None else [t for t in found if t not in expected]
    meta = {"width": W, "height": H, "negative": negative, "background": bg, "jpeg_quality": q,
            "distractors": dis, "objects": objects}
    return img, meta, stray


def _one(job) -> dict:
    seed, split, idx, negative, designs, bg_files, out = job
    for retry in range(20):
        rng = np.random.default_rng([seed, SPLITS.index(split), idx, retry])
        img, meta, stray = synth_image(rng, designs, negative, bg_files, real_bg_p=0.35)
        if not stray and (negative or meta["objects"]):
            break
    else:
        raise RuntimeError(f"could not synthesise a clean image for {split}/{idx}")
    stem, folder = f"{split}_{idx:05d}", out / split
    cv2.imwrite(str(folder / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
    W, H = meta["width"], meta["height"]
    write_label(folder, stem, [
        f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
        for x0, y0, x1, y1 in (o["bbox_xyxy"] for o in meta["objects"])])
    meta.update(image=f"{stem}.jpg", split=split)
    (folder / "meta" / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    return meta


def generate(out: Path, sizes: dict[str, int], seed: int = SEED, backgrounds: Path | None = None, neg_frac: float = 0.2,
             workers: int = 4) -> list[dict]:
    files = sorted(str(p) for p in backgrounds.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if backgrounds else []
    designs = make_designs(seed, {s: max(5, round(0.8 * sizes[s])) for s in SPLITS})
    jobs = []
    for si, split in enumerate(SPLITS):
        new_split(out, split, "meta")
        n = sizes[split]
        negatives = set(np.random.default_rng([seed, si, 7]).choice(n, round(n * neg_frac), replace=False).tolist())
        jobs += [(seed, split, i, i in negatives, designs[split], files, out) for i in range(n)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            metas = list(pool.map(_one, jobs, chunksize=4))
    else:
        metas = [_one(job) for job in jobs]
    (out / "split_manifest.json").write_text(json.dumps(
        {"seed": seed, "payloads": {s: [d["payload"] for d in designs[s]] for s in SPLITS}}, indent=1))
    return metas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "barcodes")
    ap.add_argument("--backgrounds", type=Path, default=BACKGROUNDS)
    a = ap.parse_args()
    metas = generate(a.out, IMAGES, backgrounds=a.backgrounds)
    for split in SPLITS:
        objects = [o for m in metas if m["split"] == split for o in m["objects"]]
        print(f"{split}: {IMAGES[split]} images, {len(objects)} barcodes, {sum(o['decodable'] for o in objects)} decodable")


if __name__ == "__main__":
    main()
