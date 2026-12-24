"""The shipped Workflow against a running Inference server; skipped without one.

Tests that need photos also need $ONECAM_DATA_DIR (the test images are not in the repository)."""
import base64
import json
import os
import uuid
from pathlib import Path

import barcode
import cv2
import numpy as np
import pytest
import requests
from barcode.writer import ImageWriter

from app.config import load_config
from app.results import parse_outputs

SPEC = json.loads((Path(__file__).resolve().parents[1] / "workflows/onecam_unified.json").read_text(encoding="utf-8"))


def test_spec_keeps_app_outputs_and_does_not_pin_the_model():
    assert {o["name"] for o in SPEC["outputs"]} == {"annotated", "people", "people_in_zone", "zone_status",
                                                    "cut_off_people_in_zone",
                                                    "barcode_boxes", "barcode_reads", "frame_reads", "hands", "dirt_marks",
                                                    "dirt_sure",
                                                    "event_status"}
    assert next(s for s in SPEC["steps"] if s["name"] == "detector")["model_id"] == "$inputs.model_id"


def test_only_a_hand_at_the_operators_confidence_can_start_a_track():
    steps = {s["name"]: s for s in SPEC["steps"]}
    tracker = steps["hand_tracker"]
    assert tracker["track_activation_threshold"] == tracker["high_conf_det_threshold"] == "$inputs.confidence"
    assert steps["hand_class_lock"]["vote_confidence"] == "$inputs.confidence"
    for name in ("hands_certain", "hands_locked", "hands_sure"):
        assert list(steps[name]["operations_parameters"].values()) == ["$inputs.confidence"]


@pytest.fixture(scope="module")
def live():
    cfg, session = load_config(), requests.Session()
    if cfg.api_key:
        session.headers["Authorization"] = f"Bearer {cfg.api_key}"
    try:
        paths = session.get(f"{cfg.inference_url}/openapi.json", timeout=5).json()["paths"]
    except (requests.RequestException, ValueError):
        paths = []
    if "/workflows/run_stateful" not in paths:
        pytest.skip("no Inference server with /workflows/run_stateful")

    def run(path, spec, inputs):
        if any(i["name"] == "model_id" for i in spec["inputs"]):
            inputs = {"model_id": cfg.inference["workflow_inputs"]["model_id"], **inputs}
        r = session.post(f"{cfg.inference_url}{path}", json={"specification": spec, "inputs": inputs}, timeout=60)
        r.raise_for_status()
        return r.json()["outputs"][0]
    run.url = cfg.inference_url
    return run


def two_people(t: int) -> str:
    """The first single-person test photo twice, side by side, moving slowly."""
    folder = Path(os.environ.get("ONECAM_DATA_DIR", "data")) / "people/test/images"
    labels = lambda p: (folder.parent / "labels" / (p.stem + ".txt")).read_text().split("\n")  # noqa: E731
    photo = next((p for p in sorted(folder.glob("*")) if sum(bool(x.strip()) for x in labels(p)) == 1), None)
    if photo is None:
        pytest.skip("no single-person test image")
    img = cv2.resize(cv2.imread(str(photo)), (560, 560))
    view = np.full((720, 1280, 3), 96, np.uint8)
    view[80:640, 40 + 3 * t:600 + 3 * t] = img
    view[80:640, 660 + 3 * t:1220 + 3 * t] = img
    return base64.b64encode(cv2.imencode(".jpg", view)[1].tobytes()).decode()


def post(run, path, spec, video, t, value, **inputs):
    image = {"type": "base64", "value": value, "video_metadata": {
        "video_identifier": video, "frame_number": t + 1, "fps": 5,
        "frame_timestamp": f"2026-01-01T00:00:{t / 5:09.6f}"}}
    return run(path, spec, {"image": image, **inputs})


@pytest.mark.parametrize("path,stateful", [("/workflows/run_stateful", True), ("/workflows/run", False)])
def test_tracker_state_over_http(live, path, stateful):
    spec = {"version": "1.0", "inputs": SPEC["inputs"], "outputs": [
        {"type": "JsonField", "name": "tracked", "selector": "$steps.t.tracked_detections"},
        {"type": "JsonField", "name": "new", "selector": "$steps.t.new_instances"}],
        "steps": [{"type": "roboflow_core/roboflow_object_detection_model@v2", "name": "d", "images": "$inputs.image",
                   "model_id": "$inputs.model_id", "confidence": 0.5, "class_filter": ["person"]},
                  {"type": "roboflow_core/byte_tracker@v3", "name": "t", "image": "$inputs.image",
                   "detections": "$steps.d.predictions"}]}
    video, ids, new = uuid.uuid4().hex, [], []
    for t in range(5):
        o = post(live, path, spec, video, t, two_people(t))
        ids.append([p["tracker_id"] for p in sorted(o["tracked"]["predictions"], key=lambda p: p["x"])])
        new.append(len(o["new"]["predictions"]))
    assert all(len(set(i)) == 2 for i in ids), ids
    if stateful:  # without state, ids are dealt afresh on every call, in score order
        assert all(i == ids[0] for i in ids), ids
    assert new == ([2, 0, 0, 0, 0] if stateful else [2] * 5)


@pytest.mark.parametrize("path,stateful", [("/workflows/run_stateful", True), ("/workflows/run", False)])
def test_sink_cooldown_over_http(live, path, stateful):
    """A harmless sink (GET /info on the inference server itself) stands in for the Vision Events sink."""
    spec = {"version": "1.0", "inputs": [{"type": "WorkflowImage", "name": "image"}],
            "outputs": [{"type": "JsonField", "name": "throttled", "selector": "$steps.w.throttling_status"}],
            "steps": [{"type": "roboflow_core/webhook_sink@v1", "name": "w", "url": f"{live.url}/info",
                       "method": "GET", "fire_and_forget": False, "cooldown_seconds": 30}]}
    video, blank = uuid.uuid4().hex, base64.b64encode(cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1]).decode()
    got = [post(live, path, spec, video, t, blank)["throttled"] for t in range(3)]
    assert got == ([False, True, True] if stateful else [False] * 3)


def test_zone_drawn_removed_and_drawn_again(live):
    """One video session. Without a zone, people anywhere raise the alert, from the first frame, and no zone is drawn."""
    video, seen = uuid.uuid4().hex, []
    drawn = {"type": "JsonField", "name": "zone_view", "selector": "$steps.viz_zone.image"}
    spec = {**SPEC, "outputs": [*SPEC["outputs"], drawn]}
    everything, corner = [[0, 0], [1279, 0], [1279, 719], [0, 719]], [[0, 0], [30, 0], [30, 30]]
    crossed = [[0, 0], [1279, 719], [1279, 0], [0, 719]]  # drawn in the wrong order; people stand in its parts
    value = two_people(0)
    sent = cv2.imdecode(np.frombuffer(base64.b64decode(value), np.uint8), cv2.IMREAD_COLOR).astype(int)
    for zone in (everything, [], corner, [], everything, crossed):
        for t in range(3):
            o = post(live, "/workflows/run_stateful", spec, video, len(seen) * 3 + t, value, zone=zone, confidence=0.5)
        view = cv2.imdecode(np.frombuffer(base64.b64decode(o["zone_view"]["value"]), np.uint8), cv2.IMREAD_COLOR)
        seen.append((o["zone_status"], len(o["people"]["predictions"]), len(o["people_in_zone"]["predictions"]),
                     bool(np.abs(view.astype(int) - sent).mean() > 3)))
    assert [s[0] for s in seen] == ["ALERT", "ALERT", "CLEAR", "ALERT", "ALERT", "ALERT"]
    assert all(s[1] == 2 for s in seen) and [s[2] for s in seen[:5]] == [2, 2, 0, 2, 2]
    assert [s[3] for s in (seen[0], seen[1], seen[3], seen[4])] == [True, False, False, True]


def test_without_a_zone_the_first_frame_alerts_and_an_empty_view_is_clear(live):
    empty = base64.b64encode(cv2.imencode(".jpg", np.full((720, 1280, 3), 96, np.uint8))[1].tobytes()).decode()
    assert post(live, "/workflows/run_stateful", SPEC, uuid.uuid4().hex, 0, two_people(0), zone=[])["zone_status"] == "ALERT"
    assert post(live, "/workflows/run_stateful", SPEC, uuid.uuid4().hex, 0, empty, zone=[])["zone_status"] == "CLEAR"


def test_a_person_at_the_edges_of_the_picture_alerts_without_a_zone(live):
    """The feet are often below the picture, so the box ends at its border."""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(two_people(0)), np.uint8), cv2.IMREAD_COLOR)[80:640, 40:600]
    for x in (0, 1280 - 560):
        view = np.full((720, 1280, 3), 96, np.uint8)
        view[260:720, x:x + 560] = img[:460]
        value = base64.b64encode(cv2.imencode(".jpg", view)[1].tobytes()).decode()
        video = uuid.uuid4().hex
        got = [post(live, "/workflows/run_stateful", SPEC, video, t, value, zone=[]) for t in range(4)]
        assert [o["zone_status"] for o in got] == ["ALERT"] * 4
        assert parse_outputs(got[-1], 1, 0.0).summary()["people_in_zone"] == 1


def test_a_zone_around_the_body_alerts_when_the_feet_are_below_the_picture(live):
    """A person at the camera: the box ends at the lower border, outside a zone that is drawn around head and chest."""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(two_people(0)), np.uint8), cv2.IMREAD_COLOR)[80:640, 40:600]
    near = np.full((720, 1280, 3), 96, np.uint8)
    near[260:720, 360:920] = img[:460]
    far = np.full((720, 1280, 3), 96, np.uint8)
    far[40:600, 360:920] = img  # the lower end of the box is in the picture and outside the zone: not inside
    zones = {"around": [[400, 200], [880, 200], [880, 660], [400, 660]], "beside": [[0, 200], [200, 200], [200, 660], [0, 660]]}
    got = {}
    for name, view, zone in (("near", near, "around"), ("near beside", near, "beside"), ("far", far, "beside")):
        value, video = base64.b64encode(cv2.imencode(".jpg", view)[1].tobytes()).decode(), uuid.uuid4().hex
        got[name] = [post(live, "/workflows/run_stateful", SPEC, video, t, value, zone=zones[zone])["zone_status"]
                     for t in range(4)][1:]  # the tracker reports a new person from the second frame
    assert got == {"near": ["ALERT"] * 3, "near beside": ["CLEAR"] * 3, "far": ["CLEAR"] * 3}


def test_barcode_boxes_and_reads_stay_aligned(live):
    """Two different printed barcodes in one view: each read must decode to the code its own box covers."""
    codes = ["ONECAM-A1", "ONECAM-B2"]
    view = np.full((720, 1280, 3), 140, np.uint8)
    for code, x0 in zip(codes, (60, 700)):
        img = np.array(barcode.get("code128", code, writer=ImageWriter()).render().convert("RGB"))
        img = cv2.resize(img, (520, int(520 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        view[200:200 + img.shape[0], x0:x0 + 520] = img
    value, video = base64.b64encode(cv2.imencode(".jpg", view)[1].tobytes()).decode(), uuid.uuid4().hex
    for t in range(3):
        o = post(live, "/workflows/run_stateful", SPEC, video, t, value)
        boxes, reads = o["barcode_boxes"]["predictions"], o["barcode_reads"]
        assert len(boxes) == len(reads) == 2
        by_x = sorted(zip(boxes, reads), key=lambda x: x[0]["x"])
        assert [r["predictions"][0]["data"] for _, r in by_x] == codes


@pytest.mark.parametrize("confidence", [0.05, 0.5, 0.95])
def test_barcodes_do_not_depend_on_the_confidence_slider(live, confidence):
    img = np.array(barcode.get("code128", "ONECAM-C3", writer=ImageWriter()).render().convert("RGB"))
    view = np.full((720, 1280, 3), 140, np.uint8)
    img = cv2.resize(img, (420, int(420 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    view[200:200 + img.shape[0], 400:820] = img
    value = base64.b64encode(cv2.imencode(".jpg", view)[1].tobytes()).decode()
    o = post(live, "/workflows/run_stateful", SPEC, uuid.uuid4().hex, 0, value, confidence=confidence)
    assert [r["predictions"][0]["data"] for r in o["barcode_reads"] if r["predictions"]] == ["ONECAM-C3"]
    assert [r["data"] for r in o["frame_reads"]["predictions"]] == ["ONECAM-C3"]


def test_only_code_128_is_read(live):
    """EAN-13 stands for the symbologies that are switched off in deploy/edge/code128.py."""
    img = np.array(barcode.get("ean13", "4006381333931", writer=ImageWriter()).render().convert("RGB"))
    value = base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
    o = post(live, "/workflows/run_stateful", SPEC, uuid.uuid4().hex, 0, value)
    assert not o["frame_reads"]["predictions"] and not any(r["predictions"] for r in o["barcode_reads"])


HAND_STEPS = ("detector", "class_confidence", "hands", "continue_confidence", "hand_confidence", "dirty_hands", "clean_hands",
              "clean_only", "hands_certain", "dirty_and_certain", "dirty_certain", "dirty_weak", "hands_not_certain",
              "hands_judged")


def iou(a, b):
    ax, ay, bx, by = a["x"] - a["width"] / 2, a["y"] - a["height"] / 2, b["x"] - b["width"] / 2, b["y"] - b["height"] / 2
    w = min(ax + a["width"], bx + b["width"]) - max(ax, bx)
    h = min(ay + a["height"], by + b["height"]) - max(ay, by)
    inter = max(0, w) * max(0, h)
    return inter / (a["width"] * a["height"] + b["width"] * b["height"] - inter)


@pytest.mark.parametrize("confidence", [0.5, 0.7])
def test_no_hand_is_shown_below_the_operators_confidence(live, confidence):
    """Real photos, also ones whose best hand score is between 0.6 x confidence and confidence: those must show no hand."""
    folder = Path(os.environ.get("ONECAM_DATA_DIR", "data")) / "dataset/test/images"
    photos = [f for kind, step in (("people", 2), ("clean_real", 12), ("dirty_real", 6))
              for f in sorted(folder.glob(f"{kind}__*"))[::step]]
    if not photos:
        pytest.skip("no real test photos")
    spec = {**SPEC, "outputs": SPEC["outputs"] + [{"type": "JsonField", "name": "raw", "selector": "$steps.hands.predictions"}]}
    weak = shown = 0
    for f in photos:
        value, video = base64.b64encode(f.read_bytes()).decode(), uuid.uuid4().hex
        for t in range(3):
            o = post(live, "/workflows/run_stateful", spec, video, t, value, confidence=confidence)
        hands = o["hands"]["predictions"]
        best = max((p["confidence"] for p in o["raw"]["predictions"]), default=0)
        assert all(h["confidence"] >= confidence for h in hands), f.name
        assert {(h["class"], h["class_id"]) for h in hands} <= {("clean_hand", 1), ("dirty_hand", 3)}  # ids choose the colours
        assert bool(hands) == (best >= confidence), f.name
        weak, shown = weak + (0.6 * confidence <= best < confidence), shown + bool(hands)
    assert weak and shown


@pytest.mark.parametrize("confidence", [0.5, 0.8])
def test_dirty_hand_wins_over_overlapping_clean_hand(live, confidence):
    """The shipped hand steps: dirty at 0.6 x confidence counts, replaces a clean box on the same hand, nothing else is lost."""
    steps = [s for s in SPEC["steps"] if s["name"] in HAND_STEPS]
    needed = {"hand_confidence", "dirty_hands", "clean_hands", "clean_only", "hands_judged"}
    assert needed <= {s["name"] for s in steps}
    spec = {"version": "1.0", "inputs": SPEC["inputs"], "steps": steps, "outputs": [
        {"type": "JsonField", "name": "raw", "selector": "$steps.hands.predictions"},
        {"type": "JsonField", "name": "judged", "selector": "$steps.hands_judged.predictions"}]}
    folder = Path(os.environ.get("ONECAM_DATA_DIR", "data")) / "dataset/test/images"
    photos = sorted(folder.glob("dirty_real__*"))[:12]
    if not photos:
        pytest.skip("no real test photos")
    replaced = 0
    for f in photos:
        value = base64.b64encode(f.read_bytes()).decode()
        o = live("/workflows/run", spec, {"image": {"type": "base64", "value": value}, "confidence": confidence})
        raw, judged = o["raw"]["predictions"], o["judged"]["predictions"]
        dirty = [p for p in raw if p["class"] == "dirty_hand" and p["confidence"] >= 0.6 * confidence]
        clean = [p for p in raw if p["class"] == "clean_hand"]
        got = [p for p in judged if p["class"] == "clean_hand"]
        assert sum(p["class"] == "dirty_hand" for p in judged) == len(dirty)
        assert all(iou(c, d) < 0.6 for c in got for d in dirty)
        assert len(got) >= sum(all(iou(c, d) == 0 for d in dirty) for c in clean)
        replaced += len(clean) - len(got)
    assert replaced > 0 or confidence != 0.5  # the shipped setting must actually exercise the rule
