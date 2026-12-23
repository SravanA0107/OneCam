"""Paint visible dirt on clean hands (real photos): smudges, streaks, specks and grime on an estimated skin mask.

For every source image it writes, in the same split:
  <name>.jpg          the original
  <name>__dirty.jpg   1 to 6 marks on some hands; those hands become `dirty_hand` and every visible mark a `dirt_mark`
  <name>__neg.jpg     shadows, highlights and colour casts, which must not be learned as dirt; labels unchanged

    python -m training.paint_dirt
"""
from __future__ import annotations

import argparse
import shutil
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from training.yolo import CLEAN_HAND, DATA_DIR, DIRT_MARK, DIRTY_HAND, SPLITS, new_split, write_label

SEED = 20261223
DIRTY_SHARE, NEGATIVE_SHARE = 0.85, 0.25

# name: (multiply factor RGB, pigment RGB, multiply weight k, sampling weight, allowed mark types or None=all)
PALETTE: dict[str, tuple] = {
    "oil_black":    ((0.20, 0.18, 0.16), (0.07, 0.06, 0.05), 0.75, 3.0, None),
    "grease_brown": ((0.42, 0.31, 0.21), (0.20, 0.13, 0.08), 0.70, 2.5, None),
    "soil_brown":   ((0.60, 0.44, 0.30), (0.36, 0.25, 0.15), 0.55, 2.5, None),
    "mud_dark":     ((0.48, 0.40, 0.32), (0.27, 0.22, 0.16), 0.60, 1.5, None),
    "cocoa":        ((0.50, 0.33, 0.22), (0.30, 0.18, 0.10), 0.65, 1.0, None),
    "dust_grey":    ((0.66, 0.66, 0.66), (0.50, 0.50, 0.50), 0.40, 1.2, None),
    "graphite":     ((0.34, 0.35, 0.37), (0.20, 0.21, 0.23), 0.65, 1.2, None),
    "ink_black":    ((0.22, 0.22, 0.27), (0.08, 0.08, 0.12), 0.75, 1.0, ("streak", "dots", "smudge")),
    "ink_blue":     ((0.30, 0.40, 0.78), (0.12, 0.18, 0.55), 0.70, 0.8, ("streak", "dots", "smudge")),
    "marker_red":   ((0.85, 0.24, 0.26), (0.68, 0.10, 0.14), 0.65, 0.3, ("streak", "dots")),
    "paint_white":  ((1.00, 1.00, 1.00), (0.90, 0.90, 0.87), 0.10, 0.25, ("dots",)),
    "paint_blue":   ((0.35, 0.50, 0.85), (0.20, 0.35, 0.70), 0.20, 0.2, ("dots",)),
}
MARK_TYPES = {"smudge": 0.34, "streak": 0.26, "dots": 0.22, "grime": 0.18}


@dataclass
class Params:
    min_skin: float = 0.15        # skip hand if skin covers < this fraction of its box
    min_hand_px: int = 40         # skip hand boxes whose short side is below this
    min_mark_px: int = 10         # every labelled mark's visible bbox must be at least this in w and h
    min_delta_e: float = 12.0     # mean CIE76 deltaE (Lab) over the mark's visible pixels vs the original skin
    vis_alpha: float = 0.25       # pixel counts as visible dirt if effective alpha > this
    area_min: float = 0.003       # target mark area, fraction of hand box area (log-uniform)
    area_max: float = 0.08
    alpha_min: float = 0.35
    alpha_max: float = 0.90
    merge_iou: float = 0.3
    merge_contain: float = 0.8    # also merge a box that is >= 80 % inside another
    max_tries: int = 6


@dataclass
class Mark:
    box: tuple[int, int, int, int]   # x1, y1, x2, y2 (exclusive), image coordinates
    area_px: int
    delta_e: float


# -- utils --
def stable_rng(seed: int, *parts: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32("|".join(parts).encode())])


def noise(shape: tuple[int, int], scale: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth value noise in [0,1]
    `scale` = feature size in px."""
    h, w = shape
    gh, gw = max(2, int(round(h / max(scale, 1.0))) + 2), max(2, int(round(w / max(scale, 1.0))) + 2)
    g = rng.random((gh, gw), dtype=np.float32)
    n = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    n -= n.min()
    return n / max(float(n.max()), 1e-6)


def overlap(a, b) -> tuple[float, float]:
    """(IoU, intersection over the smaller box) of two corner boxes."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    union, smaller = area_a + area_b - inter, min(area_a, area_b)
    return inter / union if union > 0 else 0.0, inter / smaller if smaller > 0 else 0.0


def merge_marks(marks: list[Mark], p: Params) -> list[Mark]:
    marks = list(marks)
    changed = True
    while changed:
        changed = False
        for i in range(len(marks)):
            for j in range(i + 1, len(marks)):
                a, b = marks[i], marks[j]
                iou, contained = overlap(a.box, b.box)
                if iou > p.merge_iou or contained > p.merge_contain:
                    box = (min(a.box[0], b.box[0]), min(a.box[1], b.box[1]), max(a.box[2], b.box[2]),
                           max(a.box[3], b.box[3]))
                    area = a.area_px + b.area_px
                    marks[i] = Mark(box, area, (a.delta_e * a.area_px + b.delta_e * b.area_px) / area)
                    del marks[j]
                    changed = True
                    break
            if changed:
                break
    return marks


def read_labels(path: Path, w: int, h: int) -> list[tuple[int, tuple[int, int, int, int], str]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()[:5]
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        x1, y1 = max(0, int(np.floor(cx - bw / 2))), max(0, int(np.floor(cy - bh / 2)))
        x2, y2 = min(w, int(np.ceil(cx + bw / 2))), min(h, int(np.ceil(cy + bh / 2)))
        out.append((int(c), (x1, y1, x2, y2), line.strip()))
    return out


def yolo_line(cls: int, box, w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


# -- skin mask --
def skin_mask(crop_bgr: np.ndarray, context: tuple[np.ndarray, tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """Per-box skin mask (uint8 0/1).

    1. loose YCrCb skin prior, re-centred on the box-centre median colour (adaptive tolerance);
    2. if `context` = (full image, box) is given: GrabCut seeded with that mask, whose background model also
       learns from a ring OUTSIDE the box -> removes skin-coloured walls, wood, beige clothing;
    3. morphology, keep the large component(s), fill small holes.
    """
    m = _adaptive_skin(crop_bgr)
    if context is not None and m.any():
        m = _grabcut_refine(context[0], context[1], m)
    return _cleanup(m)


def _adaptive_skin(crop_bgr: np.ndarray) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    ycc = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    prior = (Cr > 131) & (Cr < 185) & (Cb > 68) & (Cb < 135) & (Y > 30) & (Cr - Cb > 7)   # >7: no white cuffs
    if prior.mean() < 0.05:
        return np.zeros((h, w), np.uint8)
    cy0, cy1, cx0, cx1 = int(h * 0.25), int(h * 0.75), int(w * 0.25), int(w * 0.75)
    centre = np.zeros_like(prior)
    centre[cy0:cy1, cx0:cx1] = True
    seed = prior & centre
    if seed.sum() < 30:
        seed = prior
    mcr, mcb = np.median(Cr[seed]), np.median(Cb[seed])
    scr = np.clip(1.4826 * np.median(np.abs(Cr[seed] - mcr)), 3.0, 9.0)
    scb = np.clip(1.4826 * np.median(np.abs(Cb[seed] - mcb)), 3.0, 9.0)
    d = np.sqrt(((Cr - mcr) / scr) ** 2 + ((Cb - mcb) / scb) ** 2)
    ys = Y[seed]
    ylo = max(25.0, float(np.percentile(ys, 2)) - 25)
    return (prior & (d < 3.0) & (ylo < Y)).astype(np.uint8)


def _grabcut_refine(img: np.ndarray, box, m: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    pad = int(0.2 * max(x2 - x1, y2 - y1)) + 4
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    roi = img[Y1:Y2, X1:X2]
    big = _adaptive_skin_with_ref(roi, img[y1:y2, x1:x2])
    gc = np.where(big > 0, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)   # outside the box: background,
    inner = gc[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]                         # except skin-like (arm) = probable
    inner[:] = np.where(m > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD)
    h, w = m.shape
    core = np.zeros_like(m)
    core[int(h * .3):int(h * .7), int(w * .3):int(w * .7)] = 1
    if (m & core).sum() > 20:
        inner[(m & core) > 0] = cv2.GC_FGD
    if (gc == cv2.GC_BGD).sum() < 50:
        return m
    cv2.setRNGSeed(12345)   # GrabCut's k-means init uses OpenCV's global RNG -> reseed for determinism
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, gc, None, bg, fg, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    out = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    return out & m


def _adaptive_skin_with_ref(roi: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Loose skin prior on `roi` (used to keep skin-like pixels outside the box as 'probable' background)."""
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Cr, Cb = ycc[..., 1], ycc[..., 2]
    return ((Cr > 128) & (Cr < 185) & (Cb > 68) & (Cb < 135)).astype(np.uint8)


def _cleanup(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    k = max(3, int(round(min(h, w) * 0.02)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    k2 = 3   # small close only: a big one bridges the background gaps between fingers; holes are filled below
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros((h, w), np.uint8)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= 0.3 * areas.max() and a >= 0.02 * h * w]
    m = np.isin(lab, keep).astype(np.uint8)
    # fill small holes (nails, creases) but not large background gaps between fingers
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        touches = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches and a < 0.03 * h * w:
            m[lab == i] = 1
    return m


def chroma_consistent(crop_bgr: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Keep only mask pixels whose Lab chroma (a*, b*
    lightness ignored so shading is kept) is close to the
    hand's dominant skin chroma. Removes tan cardboard / wood that GrabCut let into the mask."""
    if m.sum() < 50:
        return m
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)[..., 1:]
    px = lab[m > 0]
    med = np.median(px, 0)
    mad = np.median(np.abs(px - med), 0) * 1.4826
    tol = np.maximum(3.5 * mad, 6.0)
    d = np.sqrt((((lab - med) / tol) ** 2).sum(-1))
    return (m.astype(bool) & (d < 1.0)).astype(np.uint8)


def safe_mask(m: np.ndarray) -> np.ndarray:
    """Erode so the painted marks (and their blur halo) never reach the skin boundary."""
    h, w = m.shape
    e = max(2, int(round(min(h, w) * 0.015)))
    return cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))


def sharpness_sigma(crop_bgr: np.ndarray) -> float:
    """Blur (px) to give the painted mark the same softness as the local image."""
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lv = float(cv2.Laplacian(g, cv2.CV_32F).var())
    return float(np.interp(np.log10(max(lv, 1.0)), [1.0, 3.0], [1.6, 0.45]))


# -- mark shapes --
def _pick_point(mask: np.ndarray, rng) -> tuple[int, int]:
    ys, xs = np.nonzero(mask > 0.5)
    i = rng.integers(len(ys))
    return int(xs[i]), int(ys[i])


def shape_smudge(mask, area, rng) -> np.ndarray:
    h, w = mask.shape
    r = np.sqrt(area / np.pi)
    cx, cy = _pick_point(mask, rng)
    ax = rng.uniform(1.0, 2.2)
    th = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    u = dx * np.cos(th) + dy * np.sin(th)
    v = -dx * np.sin(th) + dy * np.cos(th)
    e = np.sqrt((u / (r * ax)) ** 2 + (v / (r / ax)) ** 2)
    f = 1.0 - e + 0.6 * (noise((h, w), r * 0.6, rng) - 0.5) + 0.25 * (noise((h, w), r * 0.2, rng) - 0.5)
    a = np.clip(f / 0.35, 0, 1)
    a *= 0.45 + 0.55 * noise((h, w), max(2.0, r * 0.12), rng)     # uneven density (rubbed-in look)
    broken = np.clip((noise((h, w), max(1.5, r * 0.07), rng) - 0.15) / 0.4, 0, 1)
    a *= 0.5 + 0.5 * broken                                          # fine broken coverage, not a flat sticker
    return cv2.GaussianBlur(a, (0, 0), max(0.6, r * 0.06))


def shape_streak(mask, area, rng) -> np.ndarray:
    h, w = mask.shape
    L = np.sqrt(area) * rng.uniform(1.8, 3.5)
    W = max(3.0, area / L)
    p0 = np.array(_pick_point(mask, rng), np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    p2 = p0 + L * np.array([np.cos(ang), np.sin(ang)], np.float32)
    p1 = (p0 + p2) / 2 + rng.uniform(-0.35, 0.35) * L * np.array([-np.sin(ang), np.cos(ang)], np.float32)
    a = np.zeros((h, w), np.float32)
    n = int(max(20, L / 1.5))
    jit = noise((1, n), n / 6, rng)[0]
    for i, t in enumerate(np.linspace(0, 1, n)):
        q = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        rad = 0.5 * W * (0.15 + 0.85 * np.sin(np.pi * t) ** 0.7) * (0.8 + 0.4 * jit[i])
        cv2.circle(a, (int(q[0]), int(q[1])), max(1, int(round(rad))), 1.0, -1, cv2.LINE_AA)
    a *= 0.5 + 0.5 * noise((h, w), max(2.0, W * 0.5), rng)        # dry-drag texture
    return cv2.GaussianBlur(a, (0, 0), max(0.6, W * 0.12))


def shape_dots(mask, area, rng) -> np.ndarray:
    h, w = mask.shape
    R = np.sqrt(area / np.pi) * 1.3
    cx, cy = _pick_point(mask, rng)
    a = np.zeros((h, w), np.float32)
    nd = int(rng.integers(10, 45))
    rmin = max(1.2, min(h, w) * 0.004)
    for _ in range(nd):
        x, y = rng.normal(cx, R / 2), rng.normal(cy, R / 2)
        rad = max(rmin, min(R * 0.15, R * 0.025 * (1 + rng.pareto(2.0))))   # many specks, few larger flecks
        axes = (max(1, int(rad * rng.uniform(0.7, 1.3))), max(1, int(rad * rng.uniform(0.7, 1.3))))
        cv2.ellipse(a, (int(x), int(y)), axes, rng.uniform(0, 180), 0, 360, float(rng.uniform(0.7, 1.0)), -1,
                    cv2.LINE_AA)
    return cv2.GaussianBlur(a, (0, 0), max(0.5, rmin * 0.3))


def shape_grime(mask, area, rng) -> np.ndarray:
    """Darkening concentrated at the hand's extreme in one direction (fingertips for raised hands)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask > 0.5)
    dirs = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    name = rng.choice(list(dirs), p=[0.55, 0.15, 0.15, 0.15])
    d = np.array(dirs[name], np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = xx * d[0] + yy * d[1]
    pv = proj[ys, xs]
    q = float(np.clip(area / max(len(ys), 1) * 1.6, 0.06, 0.4))
    thr, pmax = np.quantile(pv, 1 - q), pv.max()
    ramp = np.clip((proj - thr) / max(pmax - thr, 1.0), 0, 1)
    band = np.where(proj >= thr, 0.45 + 0.55 * ramp, 0.0).astype(np.float32)
    s = max(3.0, np.sqrt(area) * 0.25)
    patch = np.clip((noise((h, w), s, rng) - 0.3) / 0.35, 0, 1)
    a = band * patch * (0.7 + 0.3 * noise((h, w), s * 0.3, rng))
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(0.8, s * 0.15))


SHAPES = {"smudge": shape_smudge, "streak": shape_streak, "dots": shape_dots, "grime": shape_grime}


def pick_colour(kind: str, rng) -> str:
    names = [n for n, v in PALETTE.items() if v[4] is None or kind in v[4]]
    wts = np.array([PALETTE[n][3] for n in names])
    wts /= wts.sum()
    return str(rng.choice(names, p=wts))


def blend(rgb: np.ndarray, alpha: np.ndarray, colour: str, sigma: float, rng,
          limit: np.ndarray | None = None) -> np.ndarray:
    """Multiply/darken blend preserving skin texture
    result is re-blurred to match local sharpness."""
    m, pig, k = (np.array(x, np.float32) for x in PALETTE[colour][:3])
    jit = rng.uniform(0.92, 1.08, 3).astype(np.float32)
    m, pig = np.clip(m * jit, 0, 1), np.clip(pig * jit, 0, 1)
    a = alpha[..., None]
    target = k * rgb * m + (1 - k) * pig
    out = (1 - a) * rgb + a * target
    out += a * rng.normal(0, 0.012, rgb.shape).astype(np.float32)          # pigment grain
    delta = cv2.GaussianBlur(out - rgb, (0, 0), sigma)
    if limit is not None:                 # the softening halo may not spill off the skin
        delta *= limit[..., None].astype(np.float32)
    return np.clip(rgb + delta, 0, 1)


def delta_e(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
    la = cv2.cvtColor(rgb_a.astype(np.float32), cv2.COLOR_RGB2Lab)
    lb = cv2.cvtColor(rgb_b.astype(np.float32), cv2.COLOR_RGB2Lab)
    return np.sqrt(((la - lb) ** 2).sum(-1))


# -- hand painting --
def paint_hand(img_bgr: np.ndarray, box, rng, p: Params, exclude: np.ndarray) -> list[Mark]:
    """Paint 1-6 marks on the skin of `box` IN PLACE. `exclude` (crop-sized bool) = pixels that must stay clean."""
    x1, y1, x2, y2 = box
    crop = img_bgr[y1:y2, x1:x2]
    bh, bw = crop.shape[:2]
    full = skin_mask(crop, (img_bgr, box))
    full[exclude] = 0
    full = chroma_consistent(crop, full)
    sm = safe_mask(full).astype(np.float32)
    # fade marks out toward the box border so a mark is never cut by a straight box edge
    yy, xx = np.mgrid[0:bh, 0:bw]
    edge = np.minimum(np.minimum(xx, bw - 1 - xx), np.minimum(yy, bh - 1 - yy)).astype(np.float32)
    sm *= np.clip(edge / max(3.0, 0.07 * min(bw, bh)), 0, 1)
    if (sm > 0.5).sum() < 50:
        return []
    A = bw * bh
    sigma = sharpness_sigma(crop)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # dirt settles into creases/knuckle lines: weight alpha up where skin is locally darker than its surroundings
    lum = rgb.mean(-1)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), max(2.0, min(bw, bh) * 0.03))
    crease = np.clip(0.85 - hp / 0.06, 0.55, 1.25).astype(np.float32)
    n_marks = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.14, 0.24, 0.24, 0.18, 0.12, 0.08]))
    kinds, kw = list(MARK_TYPES), np.array(list(MARK_TYPES.values()))
    kw /= kw.sum()
    marks, used_grime = [], False
    min_area = max(p.area_min * A, p.min_mark_px * p.min_mark_px * 1.5)
    max_area = p.area_max * A
    if min_area >= max_area:
        return []
    for _ in range(n_marks):
        kind = str(rng.choice(kinds, p=kw))
        if kind == "grime" and used_grime:
            kind = "smudge"
        colour = pick_colour(kind, rng)
        area = float(np.exp(rng.uniform(np.log(min_area), np.log(max_area))))
        strength = rng.uniform(p.alpha_min, p.alpha_max)
        for t in range(p.max_tries):
            a = SHAPES[kind](sm, area, rng) * strength * sm * crease
            vis = a > p.vis_alpha
            npx = int(vis.sum())
            if npx and npx <= max_area * 1.25:
                ys, xs = np.nonzero(vis)
                bx = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                if bx[2] - bx[0] >= p.min_mark_px and bx[3] - bx[1] >= p.min_mark_px:
                    new = blend(rgb, a, colour, sigma, rng, full)
                    de = float(delta_e(rgb, new)[vis].mean())
                    if de >= p.min_delta_e:
                        rgb = new
                        marks.append(Mark((bx[0] + x1, bx[1] + y1, bx[2] + x1, bx[3] + y1), npx, de))
                        used_grime |= kind == "grime"
                        break
            # retry: stronger, a bit larger (or smaller if it overflowed), darker colour after two misses
            strength = min(1.0, strength + 0.12)
            area = min(max_area, area * 1.3) if npx <= max_area * 1.25 else area * 0.6
            if t >= 1 and colour in ("dust_grey", "soil_brown", "paint_white", "marker_red"):
                colour = "grease_brown" if kind != "dots" else "oil_black"
    crop[:] = cv2.cvtColor((rgb * 255 + 0.5).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return merge_marks(marks, p)


# -- hard negatives --
def add_lookalikes(img_bgr: np.ndarray, boxes, rng) -> None:
    """Shadows, highlights and colour casts: lighting changes that must NOT be learned as dirt (unlabelled)."""
    H, W = img_bgr.shape[:2]
    f = img_bgr.astype(np.float32) / 255.0
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        kinds = [k for k in ("shadow", "highlight", "cast") if rng.random() < 0.6] or ["shadow"]
        for k in kinds:
            if k == "shadow":       # soft cast shadow crossing the hand AND background (not skin-limited)
                cx, cy = rng.uniform(x1, x2), rng.uniform(y1, y2)
                ang = rng.uniform(0, np.pi)
                yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
                dist = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
                soft = max(3.0, 0.08 * max(bw, bh) * rng.uniform(0.5, 1.5))
                half = 1 / (1 + np.exp(-dist / soft))
                if rng.random() < 0.5:   # a bar-shaped shadow (e.g. from a pen or another finger)
                    width = rng.uniform(0.15, 0.4) * max(bw, bh)
                    half = np.exp(-(dist / width) ** 2)
                reach = np.zeros((H, W), np.float32)
                pad = int(0.5 * max(bw, bh))
                reach[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)] = 1
                reach = cv2.GaussianBlur(reach, (0, 0), max(2.0, pad * 0.4))
                dark = rng.uniform(0.18, 0.4)
                mult = 1 - dark * half * reach
                chan = np.array([0.92, 1.0, 1.06], np.float32)   # BGR: red darkens most -> slightly blue shadow
                f = f * (1 - (1 - mult[..., None]) * chan)
            elif k == "highlight":  # specular sheen on the skin
                c = (int(rng.uniform(x1 + bw * 0.2, x2 - bw * 0.2)), int(rng.uniform(y1 + bh * 0.2, y2 - bh * 0.2)))
                m = np.zeros((H, W), np.float32)
                ax = (max(2, int(bw * rng.uniform(0.05, 0.15))), max(2, int(bh * rng.uniform(0.05, 0.2))))
                cv2.ellipse(m, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1, cv2.LINE_AA)
                m = cv2.GaussianBlur(m, (0, 0), max(1.5, min(ax) * 0.8)) * rng.uniform(0.2, 0.45)
                f = 1 - (1 - f) * (1 - m[..., None])            # screen blend
            else:                   # mild local colour cast (warm or cool light)
                tint = np.array(rng.choice([[0.94, 1.0, 1.05], [1.06, 1.0, 0.95], [1.0, 1.04, 0.97]]), np.float32)
                m = np.zeros((H, W), np.float32)
                pad = int(0.3 * max(bw, bh))
                m[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)] = 1
                m = cv2.GaussianBlur(m, (0, 0), max(2.0, pad * 0.5))[..., None]
                f = f * (1 + m * (tint - 1))
    img_bgr[:] = (f * 255 + 0.5).clip(0, 255).astype(np.uint8)


# -- driver --
def hand_usable(img, box, p: Params) -> bool:
    """False if the hand is too small, or its skin mask cannot be trusted."""
    x1, y1, x2, y2 = box
    if min(x2 - x1, y2 - y1) < p.min_hand_px:
        return False
    m = skin_mask(img[y1:y2, x1:x2], (img, box))
    h, w = m.shape
    centre = m[h // 4:h - h // 4, w // 4:w - w // 4]
    if m.mean() < p.min_skin or centre.mean() < 0.3:   # the hand fills its box centre; if the mask doesn't,
        return False                                   # it latched onto background instead
    return not skin_like_background(img, box, m)


def skin_like_background(img, box, m, frac: float = 0.45) -> bool:
    """True if the surroundings have the hand's own skin colour (beige wall, wood): the mask is then unreliable.

    The ring around the box (excluding the box) is tested against the hand's Cr/Cb statistics
    arms and faces
    occupy part of the ring legitimately, so only a ring that is mostly 'skin' rejects the hand."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    pad = int(0.25 * max(x2 - x1, y2 - y1)) + 4
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    ring = np.ones((Y2 - Y1, X2 - X1), bool)
    ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    if ring.sum() < 0.15 * (x2 - x1) * (y2 - y1):
        return False                      # box fills the frame: nothing to compare with
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    hand = ycc[y1:y2, x1:x2][m > 0]
    mu, sd = hand[:, 1:].mean(0), np.maximum(hand[:, 1:].std(0), 2.5)
    roi = ycc[Y1:Y2, X1:X2][ring]
    d = np.sqrt((((roi[:, 1:] - mu) / sd) ** 2).sum(-1))
    return float((d < 2.0).mean()) > frac


def dirty_variant(img, labels, usable: list[int], rng, p: Params) -> tuple[np.ndarray, list[str]] | None:
    """Paint some of the usable hands. Returns the image and its label lines, or None if no mark was visible."""
    height, width = img.shape[:2]
    chosen = [i for i in usable if rng.random() < 0.75] or [usable[int(rng.integers(len(usable)))]]
    out, dirty, marks = img.copy(), set(), []
    for i in chosen:
        x1, y1, x2, y2 = labels[i][1]
        keep_clean = np.zeros((y2 - y1, x2 - x1), bool)
        for j, (c, (ox1, oy1, ox2, oy2), _) in enumerate(labels):
            if c == CLEAN_HAND and j not in chosen and min(ox2, x2) > max(ox1, x1) and min(oy2, y2) > max(oy1, y1):
                keep_clean[max(oy1, y1) - y1:min(oy2, y2) - y1, max(ox1, x1) - x1:min(ox2, x2) - x1] = True
        painted = paint_hand(out, labels[i][1], rng, p, exclude=keep_clean)
        if painted:
            dirty.add(i)
            marks += [yolo_line(DIRT_MARK, m.box, width, height) for m in painted]
    if not dirty:
        return None
    return out, [f"{DIRTY_HAND} {line.split(maxsplit=1)[1]}" if i in dirty else line
                 for i, (_, _, line) in enumerate(labels)] + marks


def run(source: Path, out: Path, seed: int = SEED, dirty_share: float = DIRTY_SHARE,
        negative_share: float = NEGATIVE_SHARE) -> dict[str, Counter]:
    p, counts = Params(), {}
    for split in SPLITS:
        folder, n = new_split(out, split), Counter()
        counts[split] = n
        for path in sorted((source / split / "images").glob("*.jpg")):
            rng, img = stable_rng(seed, split, path.stem), cv2.imread(str(path))
            height, width = img.shape[:2]
            labels = read_labels(source / split / "labels" / f"{path.stem}.txt", width, height)
            lines = [line for _, _, line in labels]
            shutil.copy2(path, folder / "images" / path.name)
            write_label(folder, path.stem, lines)
            n["original"] += 1
            usable = [i for i, (c, box, _) in enumerate(labels) if c == CLEAN_HAND and hand_usable(img, box, p)]
            if not usable:
                continue
            variants = {}
            if rng.random() < dirty_share and (painted := dirty_variant(img, labels, usable, rng, p)):
                variants["dirty"] = painted
            if rng.random() < negative_share:
                negative = img.copy()
                add_lookalikes(negative, [labels[i][1] for i in usable], rng)
                variants["neg"] = negative, lines
            for name, (pixels, variant_lines) in variants.items():
                cv2.imwrite(str(folder / "images" / f"{path.stem}__{name}.jpg"), pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
                write_label(folder, f"{path.stem}__{name}", variant_lines)
                n[name] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=DATA_DIR / "hands")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "hands_dirty")
    a = ap.parse_args()
    for split, n in run(a.source, a.out).items():
        print(split, dict(n))


if __name__ == "__main__":
    main()
