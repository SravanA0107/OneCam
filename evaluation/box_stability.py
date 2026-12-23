"""Box stability on replayed clips: the same Workflow without and with state kept between frames.

    python -m evaluation.box_stability        # needs the Inference server and $ONECAM_DATA_DIR

Clips are rendered from still test images: slow drift and hand tremor, sensor noise, brightness flicker, blur, an
abrupt exit, a clean hand that turns dirty (the painted twin of the same photo), and dirt marks on real hands.
The motion is known, so jitter is measured with the true motion removed. Metrics use the drawn boxes, not the model output.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests

from app.config import REPO_ROOT, load_config
from evaluation.evaluate import iou

FPS, W, H, PHOTO = 8, 1280, 720, 640  # the app analyses 8 to 9 frames per second
FULL_ZONE = [[1, 1], [W - 1, 1], [W - 1, H - 1], [1, H - 1]]
HANDS = ("clean_hand", "dirty_hand")
GROUPS = {"person": ("person",), "hand": HANDS, "dirt": ("dirt_mark",)}
LABELS = {"person": (0,), "hand": (2, 3), "dirt": (4,)}  # YOLO class ids


# -- clips -------------------------------------------------------------------------------------------------
def offset(t: int, seed: int, fast: bool = False) -> tuple[float, float]:
    """True motion (px) at frame t. Odd seeds: up to ~11 px/frame drift plus tremor; even seeds: nearly still;
    fast: 80 px/frame across the view (400 px/s)."""
    if fast:
        return 80.0 * (t - 1), 40.0
    k = 1.0 if seed % 2 else 0.1
    return (W - PHOTO) / 2 + k * 60 * np.sin(0.18 * t + seed), 40 + k * 14 * np.sin(0.9 * t + seed)


def render(photo: np.ndarray | None, t: int, seed: int, fast: bool = False) -> tuple[np.ndarray, tuple[float, float]]:
    rng = np.random.default_rng(seed * 1000 + t)
    dx, dy = offset(t, seed, fast)
    frame = np.full((H, W, 3), 96, np.uint8)
    if photo is not None:
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        cv2.warpAffine(photo, m, (W, H), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
    if t % 4 == 2:
        frame = cv2.GaussianBlur(frame, (0, 0), 1.0 + 2.0 * rng.random())
    gain = 1.0 + 0.30 * np.sin(2.1 * t + seed)
    noise = rng.normal(0, 9, (H, W, 1)).astype(np.float32)
    return np.clip(frame.astype(np.float32) * gain + noise, 0, 255).astype(np.uint8), (dx, dy)


def has_label(image: Path, ids: tuple[int, ...]) -> bool:
    f = image.parent.parent / "labels" / (image.stem + ".txt")
    return f.exists() and any(int(float(x.split()[0])) in ids for x in f.read_text().splitlines() if x.strip())


def pick(images: list[Path], n: int) -> list[Path]:
    """n images spread evenly over the sorted list: deterministic, not chosen by result."""
    return [images[int(i * len(images) / n)] for i in range(min(n, len(images)))]


def build_clips(data: Path, n: int) -> list[dict]:
    """A clip is a list of (photo path or None) per frame."""
    people = [p for p in sorted((data / "people/test/images").glob("*")) if has_label(p, LABELS["person"])]
    hands_dir = data / "hands_dirty/test/images"
    dirty = [p for p in sorted(hands_dir.glob("*__dirty.*")) if has_label(p, LABELS["hand"])]
    pairs = [(p.with_name(p.name.replace("__dirty", "")), p) for p in dirty]
    pairs = [x for x in pairs if x[0].exists()]
    clean = [p for p in sorted(hands_dir.glob("*")) if "__" not in p.stem.split("__", 1)[-1]
             and has_label(p, LABELS["hand"])]
    clips = [{"name": f"person{i}", "group": "person", "seed": i + 1, "frames": [None] * 2 + [p] * 14 + [None] * 6}
             for i, p in enumerate(pick(people, n))]
    clips += [{"name": f"hand{i}", "group": "hand", "seed": i + 11, "frames": [None] + [p] * 14 + [None] * 6}
              for i, p in enumerate(pick(clean, n))]
    clips += [{"name": f"switch{i}", "group": "hand", "seed": i + 21, "switch": 8, "frames": [a] * 8 + [b] * 12}
              for i, (a, b) in enumerate(pick(pairs, n))]
    clips += [{"name": f"fast{i}", "group": "hand", "seed": i + 31, "fast": True, "frames": [None] + [p] * 8}
              for i, p in enumerate(pick(clean, n))]
    marks = [p for p in sorted((data / "dataset/test/images").glob("dirty_real__*")) if has_label(p, LABELS["dirt"])]
    clips += [{"name": f"dirt{i}", "group": "dirt", "seed": i + 41, "frames": [None] + [p] * 14 + [None] * 6}
              for i, p in enumerate(pick(marks, 3 * n))]  # more clips: many small marks are never found
    return clips


# -- running -----------------------------------------------------------------------------------------------
def poster(path: str):
    """A function that posts one Workflow request to `path` and returns (response, seconds)."""
    cfg, session = load_config(), requests.Session()
    if cfg.api_key:
        session.headers["Authorization"] = f"Bearer {cfg.api_key}"

    def post(body: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        r = session.post(f"{cfg.inference_url}{path}", json=body, timeout=120)
        r.raise_for_status()
        return r.json(), time.perf_counter() - t0
    return post


def with_drawn_output(spec: dict) -> dict:
    spec = json.loads(json.dumps(spec))
    drawn = [s["predictions"] for s in spec["steps"] if s["type"].startswith("roboflow_core/bounding_box_vis")]
    spec["outputs"] += [{"type": "JsonField", "name": f"drawn{i}", "selector": s} for i, s in enumerate(drawn)]
    if any(s["name"] == "hands_stable" for s in spec["steps"]):
        spec["outputs"].append({"type": "JsonField", "name": "hand_tracks",
                                "selector": "$steps.hands_stable.tracked_detections"})
    return spec


def run_clip(post, spec: dict, clip: dict, confidence: float, model_id: str | None) -> list[dict]:
    video, cache, out = f"stab-{clip['name']}-{uuid.uuid4().hex[:8]}", {}, []
    for t, path in enumerate(clip["frames"]):
        if path is not None and path not in cache:
            cache = {path: cv2.resize(cv2.imread(str(path)), (PHOTO, PHOTO))}
        frame, off = render(cache.get(path), t, clip["seed"], clip.get("fast", False))
        jpg = base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
        stamp = f"2026-01-01T00:00:{t / FPS:09.6f}"
        image = {"type": "base64", "value": jpg, "video_metadata": {
            "video_identifier": video, "frame_number": t + 1, "fps": FPS, "frame_timestamp": stamp,
            "comes_from_video_file": False}}
        inputs = {"image": image, "zone": FULL_ZONE, "confidence": confidence, "disable_events": True}
        if model_id:
            inputs["model_id"] = model_id
        res, dt = post({"specification": spec, "inputs": inputs})
        o = res["outputs"][0]
        boxes = [{"cls": p["class"], "conf": p["confidence"], "id": p.get("tracker_id"),
                  "xyxy": [p["x"] - p["width"] / 2 - off[0], p["y"] - p["height"] / 2 - off[1],
                           p["x"] + p["width"] / 2 - off[0], p["y"] + p["height"] / 2 - off[1]]}
                 for k in o if k.startswith("drawn") for p in o[k]["predictions"]]
        ids = {k: [p.get("tracker_id") for p in o[k]["predictions"]] for k in ("people", "hand_tracks") if k in o}
        out.append({"boxes": boxes, "zone": o["zone_status"], "ids": ids, "ms": dt * 1000,
                    "aligned": len(o["barcode_boxes"]["predictions"]) == len(o["barcode_reads"] or [])})
    return out


# -- metrics -----------------------------------------------------------------------------------------------
def link(prev: list[dict], cur: list[dict], thr: float = 0.3) -> list[tuple[int, int]]:
    """Greedy one-to-one IoU matching in photo coordinates."""
    pairs = sorted(((iou(a["xyxy"], b["xyxy"]), i, j) for i, a in enumerate(prev) for j, b in enumerate(cur)),
                   reverse=True)
    used_i, used_j, out = set(), set(), []
    for v, i, j in pairs:
        if v >= thr and i not in used_i and j not in used_j:
            used_i.add(i), used_j.add(j), out.append((i, j))
    return out


def clip_metrics(clip: dict, res: list[dict], raw_first: int | None = None) -> dict:
    """Events between consecutive frames that both show the photo; the entry, exit and switch are not counted
    as flicker (after the switch, the one expected class change per hand is reported as latency instead)."""
    names, frames = GROUPS[clip["group"]], clip["frames"]
    seq = [[b for b in r["boxes"] if b["cls"] in names] for r in res]
    shown = [t for t, p in enumerate(frames) if p is not None]
    first, last = shown[0], shown[-1]
    events = flips = 0
    chains: list[list[tuple[float, float]]] = []
    active: dict[int, int] = {}
    started = False
    for t in range(first, last + 1):
        prev = seq[t - 1] if t > first else []
        pairs = link(prev, seq[t]) if t > first else []
        if started:
            events += len(prev) - len(pairs) + len(seq[t]) - len(pairs)
        started = started or bool(seq[t])
        flips += sum(prev[i]["cls"] != seq[t][j]["cls"] for i, j in pairs)
        nxt = {}
        for i, j in pairs:
            nxt[j] = active[i]
        for j, b in enumerate(seq[t]):
            if j not in nxt:
                chains.append([])
                nxt[j] = len(chains) - 1
            x0, y0, x1, y1 = b["xyxy"]
            chains[nxt[j]].append(((x0 + x1) / 2, (y0 + y1) / 2))
        active = nxt
    sd = [float(np.sqrt(np.var(np.array(c), axis=0).sum())) for c in chains if len(c) >= 4]
    steps = [d for c in chains for d in np.hypot(*np.diff(np.array(c), axis=0).T)] if chains else []
    m = {"events": events, "flips": flips, "jitter_px": statistics.fmean(sd) if sd else None,
         "shake_px": float(np.sqrt(np.mean(np.square(steps)))) if len(steps) else None,
         "coverage": statistics.fmean(bool(seq[t]) for t in range(first, last + 1))}
    if frames[-1] is None:
        tail = [t for t in range(last + 1, len(frames)) if seq[t]]
        m["ghost_frames"] = (tail[-1] - last) if tail else 0
    if clip["group"] == "person":
        alert = next((t for t in range(first, len(res)) if res[t]["zone"] == "ALERT"), None)
        m["first_alert"] = alert
        if raw_first is not None:
            m["alert_delay_frames"] = None if alert is None else alert - raw_first
    if "switch" in clip:
        k = clip["switch"]
        dirty = [any(b["cls"] == "dirty_hand" for b in s) for s in seq]
        m["dirty_before_switch"] = sum(dirty[:k])
        m["switch_frames"] = next((t - k + 1 for t in range(k, len(seq) - 1) if dirty[t] and dirty[t + 1]),
                                  None)  # shown and still shown in the next frame
        m["flips"] = max(0, m["flips"] - bool(m["switch_frames"]))  # the one real change is not a false flip
    return m


def summarise(clips: list[dict], runs: dict[str, dict]) -> dict:
    out = {}
    for group, key in (("person", "person"), ("hand", "hand"), ("switch", "switch"), ("fast", "fast"), ("dirt", "dirt")):
        ms = [runs[c["name"]]["metrics"] for c in clips if c["name"].startswith(key)]
        mean = lambda k: round(statistics.fmean(v), 2) if (v := [m[k] for m in ms if m.get(k) is not None]) else None  # noqa: E731,B023
        s = {"clips": len(ms), "events_per_clip": mean("events"), "flips_per_clip": mean("flips"),
             "coverage": mean("coverage")}
        if group in ("person", "hand", "dirt"):
            s["ghost_s_max"] = max(m["ghost_frames"] for m in ms) / FPS
        if group == "person":
            d = [m["alert_delay_frames"] for m in ms if m.get("alert_delay_frames") is not None]
            s["alert_delay_frames_max"] = max(d) if d else None
        if group == "switch":
            lat = [m["switch_frames"] / FPS for m in ms if m["switch_frames"]]
            s.update(switched=f"{len(lat)}/{len(ms)}", switch_s_median=statistics.median(lat) if lat else None,
                     switch_s_max=max(lat) if lat else None)
        out[group] = s
    frames = [r for x in runs.values() for r in x["frames"]]
    out["id_collisions"] = sum(bool(set(r["ids"]["people"]) & set(r["ids"].get("hand_tracks", []))) for r in frames)
    out["barcode_misaligned"] = sum(not r["aligned"] for r in frames)
    out["ms_median"] = round(statistics.median(r["ms"] for r in frames), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=int, default=3, help="clips per kind (person, hand, switch, fast)")
    ap.add_argument("--confidence", type=float, help="default: the setting in configs/app.yaml")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results/box_stability.json")
    a = ap.parse_args()
    cfg = load_config()
    a.confidence = a.confidence or float(cfg.inference["confidence"])
    spec = with_drawn_output(json.loads(cfg.workflow_path.read_text(encoding="utf-8")))
    clips = build_clips(Path(os.environ.get("ONECAM_DATA_DIR") or "data"), a.clips)
    posts = {"stateless": poster("/workflows/run"), "stateful": poster("/workflows/run_stateful")}
    runs = {mode: {} for mode in posts}
    for clip in clips:
        first_seen = None
        for mode, post in posts.items():  # stateless first: it shows when the detector first sees the person
            frames = run_clip(post, spec, clip, a.confidence, cfg.inference["workflow_inputs"]["model_id"])
            if mode == "stateless":
                first_seen = next((t for t, r in enumerate(frames) if any(b["cls"] == "person" for b in r["boxes"])), None)
            runs[mode][clip["name"]] = {"frames": frames, "metrics": clip_metrics(clip, frames, first_seen)}
    report = {"confidence": a.confidence, "fps": FPS,
              "summary": {mode: summarise(clips, r) for mode, r in runs.items()},
              "per_clip": {mode: {name: x["metrics"] for name, x in r.items()} for mode, r in runs.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
