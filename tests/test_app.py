"""Operator-app unit tests with fakes: no camera or inference server needed."""
import threading
import time

import cv2
import pytest
import requests
from fakes import FULL_OUTPUT, IMG, FakeClient, LiveServer

from app import inference
from app.camera import CONNECTED, DISCONNECTED, CameraWorker
from app.config import Config
from app.frames import LatestFrame
from app.inference import OFFLINE, ONLINE, InferenceWorker
from app.results import parse_outputs
from app.server import OneCam, create_app
from app.smoothing import BarcodeTracker
from app.zones import load_zones, safety_zone, save_zones


class FakeCap:
    def __init__(self, reads):
        self.reads = list(reads)

    def read(self):
        time.sleep(0.002)
        ok = self.reads.pop(0) if self.reads else False
        return (True, IMG) if ok else (False, None)

    def release(self):
        pass


def make_worker(client, frames=None, **kw):
    frames = frames or LatestFrame()
    w = InferenceWorker(client, frames, lambda: [[0, 0], [10, 0], [10, 10]], sleep=lambda s: None, **kw)
    w.start_inference()
    return w, frames


# ---- latest-frame dropping --------------------------------------------------------
def test_inference_processes_only_latest_frame_and_counts_skipped():
    client = FakeClient()
    w, frames = make_worker(client)
    for _ in range(5):
        frames.put(IMG)
    assert w.step(wait=0.01)
    assert client.calls == [5]  # frames 1-4 were dropped, not queued
    for _ in range(3):
        frames.put(IMG)
    assert w.step(wait=0.01)
    assert client.calls == [5, 8] and w.frames_skipped == 2
    assert not w.step(wait=0.01)  # nothing new -> no duplicate inference


# ---- offline fallback never shows stale detections ---------------------------------
def test_offline_clears_result_and_recovers():
    client = FakeClient()
    w, frames = make_worker(client)
    frames.put(IMG)
    w.step(wait=0.01)
    assert w.status == ONLINE and w.live_result() is not None
    client.fail = True
    frames.put(IMG)
    w.step(wait=0.01)
    assert w.status == OFFLINE and w.live_result() is None and "server down" in w.error
    assert w.backoff > w.retry_min
    client.fail = False
    frames.put(IMG)
    w.step(wait=0.01)
    assert w.status == ONLINE and w.live_result() is not None and w.backoff == w.retry_min


def test_old_result_is_not_live():
    now = [100.0]
    w, frames = make_worker(FakeClient(), clock=lambda: now[0], max_result_age=2.0)
    frames.put(IMG, ts=99.9)
    w.step(wait=0.01)
    assert w.live_result() is not None
    now[0] = 103.0  # no new result for 3 s (e.g. camera frozen)
    assert w.live_result() is None and w.fps == 0.0 and w.latency_ms is None


def test_stop_clears_result():
    w, frames = make_worker(FakeClient())
    frames.put(IMG)
    w.step(wait=0.01)
    w.stop_inference()
    assert w.live_result() is None and w.status == "STOPPED"


def test_display_offline_serves_raw_frame(tmp_path):
    oc = make_onecam(tmp_path, FakeClient(fail=True))
    oc.frames.put(IMG)
    oc.camera.status = CONNECTED
    oc.worker.start_inference()
    oc.worker.step(wait=0.01)
    key, jpg = oc.display_frame()
    assert key.startswith("r") and jpg[:2] == b"\xff\xd8"
    s = oc.state()
    assert s["live"] is False and s["inference"]["status"] == OFFLINE
    assert s["people"] == 0 and s["barcodes"] == [] and s["zone_status"] == "UNKNOWN"


# ---- camera reconnect state machine -------------------------------------------------
def test_camera_reconnect_state_machine():
    opens = [None, FakeCap([True, True, False]), FakeCap([True])]
    sleeps = []
    frames = LatestFrame()
    cam = CameraWorker(lambda: opens.pop(0), frames, sleep=sleeps.append, backoff_min=0.5, backoff_max=2.0)
    assert cam.step() == DISCONNECTED and sleeps == [0.5]  # device absent
    assert cam.step() == CONNECTED and cam.backoff == 0.5  # opened, backoff reset
    assert cam.step() == CONNECTED and frames.latest().seq == 1
    cam.step()
    assert cam.step() == DISCONNECTED and frames.latest() is None  # read failure clears the frame
    assert cam.step() == CONNECTED
    assert cam.step() == CONNECTED and frames.latest() is not None


def test_camera_backoff_is_capped():
    sleeps = []
    cam = CameraWorker(lambda: None, LatestFrame(), sleep=sleeps.append, backoff_min=0.5, backoff_max=2.0)
    for _ in range(5):
        cam.step()
    assert sleeps == [0.5, 1.0, 2.0, 2.0, 2.0]


# ---- zones ------------------------------------------------------------------------
def test_zone_yaml_round_trip(tmp_path):
    p = tmp_path / "zones.yaml"
    data = {"frame_size": [1280, 720], "zones": [
        {"name": "safety_zone", "label": "Danger", "points": [[1, 2], [300, 2], [300, 400]]}]}
    save_zones(p, data)
    back = load_zones(p)
    assert back == data and safety_zone(back)["points"] == [[1, 2], [300, 2], [300, 400]]


def test_zone_validation_clamps_and_rejects(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    assert oc.set_zone([[-5, 10], [2000, 10], [600.4, 900]], persist=True) == [[0, 10], [1279, 10], [600, 719]]
    assert load_zones(tmp_path / "zones.yaml")["zones"][0]["points"] == [[0, 10], [1279, 10], [600, 719]]
    with pytest.raises(ValueError):
        oc.set_zone([[0, 0], [1, 1]], persist=False)


def test_a_zone_on_one_line_is_refused(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    before = oc.zone_points()
    for points in ([[10, 10], [200, 200], [400, 400]], [[5, 5]] * 3, [[100, 800], [300, 900], [500, 1000]]):
        with pytest.raises(ValueError):
            oc.set_zone(points, persist=True)
    assert oc.zone_points() == before and not (tmp_path / "zones.yaml").exists()


def test_zone_can_be_removed_and_drawn_again_across_restarts(tmp_path):
    triangle, other = [[10, 10], [500, 10], [500, 500]], [[0, 0], [90, 0], [90, 90]]
    oc = make_onecam(tmp_path, FakeClient())
    oc.set_zone(triangle, persist=True)
    oc.remove_zone()
    oc.remove_zone()  # a second page may do the same
    assert oc.zone_points() == [] and oc.state()["zone"] is None
    oc = make_onecam(tmp_path, FakeClient())  # restart: the default zone must not come back
    assert oc.zone_points() == [] and oc.state()["zone"] is None
    oc.set_zone(triangle, persist=True)
    oc.set_zone(other, persist=True)
    oc = make_onecam(tmp_path, FakeClient())
    assert oc.state()["zone"] == {"name": "Vehicle danger zone", "points": other}


def test_removing_leaves_no_other_zone_of_the_file_active(tmp_path):
    corners = [[1, 2], [300, 2], [300, 400]]
    save_zones(tmp_path / "zones.yaml", {"frame_size": [1280, 720], "zones": [
        {"name": n, "label": n, "points": corners} for n in ("dock", "safety_zone")]})
    oc = make_onecam(tmp_path, FakeClient())
    oc.remove_zone()
    assert oc.zone_points() == [] and load_zones(tmp_path / "zones.yaml")["zones"] == []


def test_a_zone_change_that_cannot_be_saved_changes_nothing(tmp_path, monkeypatch):
    oc = make_onecam(tmp_path, FakeClient())
    before = oc.zone_points()

    def full(*_):
        raise OSError("disk full")
    monkeypatch.setattr("app.server.save_zones", full)
    with LiveServer(create_app(oc.cfg, onecam=oc)) as c:
        r = c.post("/api/control", json={"action": "remove_zone"})
        assert r.status_code == 500 and "disk full" in r.json()["detail"]
        assert c.post("/api/control", json={"action": "zone", "points": [[0, 0], [9, 0], [9, 9]]}).status_code == 500
    assert oc.zone_points() == before


def test_removing_the_zone_ends_the_alert_at_once(tmp_path):
    """Neither the alert hold nor a frame that is already at the server may bring the old zone back."""
    client = FakeClient()
    oc = make_onecam(tmp_path, client)
    oc.camera.status = CONNECTED
    oc.worker.start_inference()
    oc.frames.put(IMG)
    assert oc.worker.step(wait=0.01) and oc.state()["zone_status"] == "ALERT"

    run, sent = client.run, []

    def removed_meanwhile(frame, zone, confidence, fps):
        sent.append(zone)
        if len(sent) == 1:
            oc.remove_zone()
        return run(frame, zone, confidence, fps)
    client.run = removed_meanwhile
    oc.frames.put(IMG)
    oc.worker.step(wait=0.01)
    s = oc.state()
    assert s["zone"] is None and s["live"] is False and s["zone_status"] == "UNKNOWN"
    assert oc.display_frame()[0].startswith("r")  # not the picture with the old zone

    client.outputs = {**FULL_OUTPUT, "zone_status": "CLEAR", "people_in_zone": {"predictions": []}}
    oc.frames.put(IMG)
    oc.worker.step(wait=0.01)
    s = oc.state()
    assert sent[1] == [] and s["live"] is True and s["zone_status"] == "CLEAR"  # the new judgement, no alert hold
    assert s["people"] == 1 and s["people_in_zone"] == 0  # everything else goes on


# ---- parsing ----------------------------------------------------------------------
def test_a_person_found_by_feet_and_body_counts_once():
    a, b = ({"x": 1, "y": 1, "width": 1, "height": 1, "class": "person", "tracker_id": i} for i in (3, 4))
    out = {"zone_status": "ALERT", "people_in_zone": {"predictions": [a]}, "cut_off_people_in_zone": {"predictions": [a, b]}}
    assert parse_outputs(out, 1, 0.0).summary()["people_in_zone"] == 2


def test_full_output_parsing():
    r = parse_outputs([FULL_OUTPUT], 1, 0.0)
    s = r.summary()
    assert s["zone_status"] == "ALERT" and s["people"] == 1 and s["tracker_ids"] == [3]
    assert [b["value"] for b in s["barcodes"]] == ["4006381333931", None]
    assert s["hand_status"] == "DIRTY" and s["dirt_marks"] == 1  # dirt mark inside a clean_hand box
    assert r.annotated_jpeg[:2] == b"\xff\xd8"


@pytest.mark.parametrize("outputs", [{}, [], None, [{}], {"zone_status": None}, {"people": None, "barcode_boxes": "x"}])
def test_missing_or_malformed_keys_are_tolerated(outputs):
    s = parse_outputs(outputs, 1, 0.0).summary()
    assert s["zone_status"] == "UNKNOWN" and s["people"] == 0 and s["barcodes"] == []
    assert s["hand_status"] == "NONE" and s["dirt_marks"] == 0


def test_barcode_never_takes_the_value_of_a_neighbour_in_its_padded_crop():
    out = {"people_in_zone": {"predictions": []},
           "barcode_boxes": {"predictions": [{"x": 100, "y": 100, "width": 80, "height": 20, "confidence": 0.9}]},
           "barcode_reads": [{"predictions": [{"x": 100, "y": 118, "data": "NEIGHBOUR"}]}]}
    s = parse_outputs(out, 1, 0.0).summary()
    assert s["zone_status"] == "CLEAR" and [b["value"] for b in s["barcodes"]] == [None]


def test_a_frame_that_finishes_during_stop_is_not_kept(monkeypatch):
    """Stop arrives while the barcodes of a finished frame are being drawn."""
    frames = LatestFrame()
    w = InferenceWorker(FakeClient(), frames, lambda: [])
    drawing, draw = threading.Event(), inference.overlay_barcodes

    def slow(*a):
        drawing.set()
        time.sleep(0.2)
        return draw(*a)
    monkeypatch.setattr(inference, "overlay_barcodes", slow)
    w.start_inference()
    frames.put(IMG)
    step = threading.Thread(target=w.step)
    step.start()
    assert drawing.wait(5)
    w.stop_inference()
    step.join()
    assert w.status == "STOPPED" and w._result is None


def candidates(value, confidence=0.1, x=100):
    return [{"value": value, "confidence": confidence, "box": [x, 100, 80, 20]}]


def test_an_unsure_barcode_is_shown_only_once_its_value_was_read_twice():
    t = BarcodeTracker()
    shown = [[b["value"] for b in t.update(i * 0.12, c)] for i, c in enumerate(
        [candidates("A"), candidates(None), candidates("A"), candidates(None), [], candidates("B"), candidates("B")])]
    assert shown == [[], [], ["A"], ["A"], ["A"], ["A"], ["B"]]  # a missed read does not flicker, a new label replaces the old
    assert t.update(1.2, []) == []  # gone 0.4 s after the last box
    assert [t.update(5 + i * 0.12, candidates(None, 0.69)) for i in range(9)] == [[]] * 9


def test_a_read_of_the_whole_frame_fills_in_what_the_detector_missed():
    box = {"x": 100, "y": 100, "width": 80, "height": 20, "confidence": 0.3}
    reads = [{"x": x, "y": 100, "width": 70, "height": 15, "data": v} for x, v in ((100, "A"), (500, "B"))]
    out = {"barcode_boxes": {"predictions": [box]}, "barcode_reads": [{"predictions": []}], "frame_reads": {"predictions": reads}}
    shown = parse_outputs(out, 1, 0.0).barcodes
    assert [(b["value"], b["confidence"], b["box"][0]) for b in shown] == [("A", 0.3, 100), ("B", 0.0, 500)]


@pytest.mark.parametrize("in_crop", [True, False])
def test_two_values_for_one_label_in_one_frame_count_as_unread(in_crop):
    """Seen with a printed label: PALLET-00251 was also returned as PALLET-z."P, whose check character happens to fit."""
    box = {"x": 100, "y": 100, "width": 80, "height": 20, "confidence": 0.4}
    right, wrong = ({"x": 100, "y": 100, "width": 70, "height": 15, "data": v} for v in ("PALLET-00251", 'PALLET-z."P'))
    out = {"barcode_boxes": {"predictions": [box]}, "barcode_reads": [{"predictions": [wrong, right] if in_crop else [right]}],
           "frame_reads": {"predictions": [right] if in_crop else [right, wrong]}}
    assert [b["value"] for b in parse_outputs(out, 1, 0.0).barcodes] == [None]


def test_a_single_misread_never_replaces_the_value():
    t = BarcodeTracker()
    shown = [t.update(i * 0.15, candidates(v)) for i, v in enumerate("AAXAAXA")]
    assert [[b["value"] for b in s] for s in shown] == [[]] + [["A"]] * 6


def test_a_value_is_dropped_when_it_is_not_read_again():
    t = BarcodeTracker()
    shown = [[b["value"] for b in t.update(i * 0.125, candidates("A" if i < 2 else None, 0.9))] for i in range(16)]
    assert shown[1:13] == [["A"]] * 12 and shown[-1] == [None]


def test_a_value_is_confirmed_at_a_low_frame_rate_and_over_a_gap():
    t = BarcodeTracker()
    assert [[b["value"] for b in t.update(s, c)] for s, c in (
        (0.0, candidates("A")), (0.2, []), (0.6, []), (0.8, candidates("A")))] == [[], [], [], ["A"]]


def test_unreadable_needs_a_sure_box_in_several_frames():
    t = BarcodeTracker()
    assert [len(t.update(i * 0.12, candidates(None, c))) for i, c in enumerate([0.9, 0.1, 0.9, 0.9])] == [0, 0, 0, 1]
    t.reset()
    assert t.update(1.0, candidates(None, 0.9)) == []


def test_two_labels_side_by_side_keep_their_values_while_moving():
    t = BarcodeTracker()
    for i in range(4):
        shown = t.update(i * 0.12, candidates("A", x=100 + 60 * i) + candidates("B", x=400 + 60 * i))
    assert {b["value"]: b["box"][0] for b in shown} == {"A": 280, "B": 580}


def test_weak_dirt_marks_are_shown_but_do_not_decide_the_hand():
    mark = {"x": 0, "y": 0, "width": 2, "height": 2, "class": "dirt_mark", "confidence": 0.3}
    out = {"hands": [{"x": 0, "y": 0, "width": 10, "height": 10, "class": "clean_hand", "confidence": 0.9}],
           "dirt_marks": {"predictions": [mark]}, "dirt_sure": {"predictions": []}}
    s = parse_outputs(out, 1, 0.0).summary()
    assert s["dirt_marks"] == 1 and s["hand_status"] == "CLEAN"
    out["dirt_sure"] = {"predictions": [mark]}
    assert parse_outputs(out, 1, 0.0).hand_status == "DIRTY"


def test_hand_status_clean_and_dirty():
    clean = {"hands": [{"x": 0, "y": 0, "width": 10, "height": 10, "class": "clean_hand", "confidence": 0.9}]}
    assert parse_outputs(clean, 1, 0.0).hand_status == "CLEAN"
    dirty = {"hands": [{"x": 0, "y": 0, "width": 10, "height": 10, "class": "dirty_hand", "confidence": 0.9}]}
    assert parse_outputs(dirty, 1, 0.0).hand_status == "DIRTY"


# ---- HTTP API / state schema -----------------------------------------------------
def make_onecam(tmp_path, client):
    cfg = Config(zones_file=tmp_path / "zones.yaml", camera={"width": 1280, "height": 720},
                 inference={"manage_server": False, "info_poll_s": 0.05})
    frames = LatestFrame()
    cam = CameraWorker(lambda: None, frames, sleep=lambda s: None)
    oc = OneCam(cfg, camera=cam, client=client, frames=frames)
    oc.worker._sleep = lambda s: None
    return oc


STATE_KEYS = {"session", "camera", "inference", "live", "zone", "result_age_ms", "zone_status", "people", "people_in_zone",
              "tracker_ids", "barcodes", "hands", "hand_status", "dirt_marks"}


def test_state_schema_and_control(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    oc.camera.open_capture = lambda: FakeCap([True] * 10**5)
    app = create_app(oc.cfg, onecam=oc)
    with LiveServer(app) as c:
        assert c.get("/health").json()["ok"] is True
        s = c.get("/api/state").json()
        assert set(s) >= STATE_KEYS and s["live"] is False
        assert {"status", "running", "fps", "latency_ms", "confidence", "server", "workflow", "models"} <= set(s["inference"])
        assert s["inference"]["models"] == ["fake-model"]
        c.post("/api/control", json={"action": "start", "page": "test-page"})
        for _ in range(100):
            s = c.get("/api/state").json()
            if s["live"] and s["barcodes"]:  # a value needs two reads
                break
            time.sleep(0.02)
        assert s["live"] is True and s["zone_status"] == "ALERT" and s["people_in_zone"] == 1
        assert s["barcodes"][0]["value"] == "4006381333931" and s["hand_status"] == "DIRTY"
        assert oc.display_frame()[0].startswith("a")
        assert c.post("/api/control", json={"action": "confidence", "value": 0.35}).json()["inference"]["confidence"] == 0.35
        assert c.post("/api/control", json={"action": "confidence", "value": 2}).status_code == 400
        r = c.post("/api/control", json={"action": "zone", "points": [[10, 10], [500, 10], [500, 500]], "save": True})
        assert r.json()["zone"]["points"] == [[10, 10], [500, 10], [500, 500]]
        assert (tmp_path / "zones.yaml").exists()
        assert c.post("/api/control", json={"action": "zone", "points": [[1, 1]]}).status_code == 400
        assert c.post("/api/control", json={"action": "remove_zone"}).json()["zone"] is None
        assert c.post("/api/control", json={"action": "stop"}).json()["live"] is False
        assert c.post("/api/control", json={"action": "bogus"}).status_code == 400
        assert c.get("/").status_code == 200 and "OneCam" in c.get("/").text
        assert all(c.get(p).headers["cache-control"] == "no-cache" for p in ("/", "/static/app.js", "/static/heartbeat.js"))


def test_no_camera_signal_placeholder(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    key, jpg = oc.display_frame()
    assert key == "nosignal" and jpg[:2] == b"\xff\xd8"


def test_unified_barcode_pairing_never_invents_values():
    boxes = [{"x": x, "y": 50, "width": 80, "height": 30, "confidence": c, "class": "barcode"} for x, c in ((100, .9), (300, .8))]
    read = {"x": 101, "y": 50, "data": "SKU-10482", "class": "barcode"}
    out = {"barcode_boxes": {"predictions": boxes}, "barcode_reads": [{"predictions": [read]}, {"predictions": []}]}
    r = parse_outputs(out, 1, 0.0)
    assert [b["value"] for b in r.barcodes] == ["SKU-10482", None]


def test_model_ids_resolve_workflow_input_defaults():
    from app.inference import model_ids
    spec = {"inputs": [{"name": "model_id", "default_value": "onecam-industrial/2"}],
            "steps": [{"model_id": "$inputs.model_id"}, {"model_id": "rfdetr-medium"}]}
    assert model_ids(spec) == ["onecam-industrial/2", "rfdetr-medium"]
    assert model_ids(spec, {"model_id": "x/3"}) == ["x/3", "rfdetr-medium"]


# ---- final-review regressions ---------------------------------------------------------
def test_camera_loss_hides_fresh_result_in_state(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    oc.camera.status = CONNECTED
    oc.worker.start_inference()
    oc.frames.put(IMG)
    oc.worker.step(wait=0.01)
    assert oc.state()["live"] is True and oc.state()["zone_status"] == "ALERT"
    oc.camera.status = DISCONNECTED  # result is still < max_result_age old
    s = oc.state()
    assert s["live"] is False and s["zone_status"] == "UNKNOWN" and s["people"] == 0
    assert s["inference"]["status"] == "WAITING" and oc.display_frame()[0] == "nosignal"


def test_malformed_response_is_a_failure_not_a_stale_live_result(monkeypatch):
    import app.inference as inf
    client = FakeClient()
    w, frames = make_worker(client)
    frames.put(IMG)
    assert w.step(wait=0.01) and w.live_result() is not None

    def boom(*a, **k):
        raise ValueError("bad payload")
    monkeypatch.setattr(inf, "parse_outputs", boom)
    frames.put(IMG)
    assert not w.step(wait=0.01)
    assert w.status == OFFLINE and w.live_result() is None and "bad payload" in w.error


def test_non_numeric_confidence_is_rejected(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    app = create_app(oc.cfg, onecam=oc)
    with LiveServer(app) as c:
        assert c.post("/api/control", json={"action": "confidence", "value": "abc"}).status_code == 400
        assert c.post("/api/control", json={"action": "confidence", "value": None}).status_code == 400


def test_smoother_alert_raises_at_once_and_holds_before_clearing():
    from app.smoothing import VerdictSmoother
    v = VerdictSmoother()
    assert v.update(0.0, "ALERT", "NONE")[0] == "ALERT"
    assert v.update(0.8, "CLEAR", "NONE")[0] == "ALERT"
    assert v.update(1.1, "CLEAR", "NONE")[0] == "CLEAR"


def test_smoother_hand_majority_tie_gone_and_reset():
    from app.smoothing import VerdictSmoother
    v = VerdictSmoother()
    assert v.update(0.0, "CLEAR", "CLEAN")[1] == "CLEAN"
    assert v.update(0.2, "CLEAR", "DIRTY")[1] == "DIRTY"   # tie -> DIRTY
    assert v.update(0.4, "CLEAR", "CLEAN")[1] == "CLEAN"
    assert v.update(1.2, "CLEAR", "NONE")[1] == "NONE"     # hand gone
    v.update(2.0, "ALERT", "DIRTY")
    v.reset()
    assert v.update(2.1, "CLEAR", "NONE") == ("CLEAR", "NONE")


def test_blocked_camera_read_is_not_reported_as_connected():
    now = [0.0]
    cam = CameraWorker(lambda: FakeCap([True] * 5), LatestFrame(), sleep=lambda s: None, stall_s=3.0, clock=lambda: now[0])
    cam.step(), cam.step()
    now[0] = 2.9
    assert cam.status == CONNECTED
    now[0] = 3.1  # read() has not returned for more than stall_s
    assert cam.status == DISCONNECTED
    cam.step()
    assert cam.status == CONNECTED


def test_pixel_format_is_requested_after_the_frame_size(monkeypatch):
    """DirectShow falls back to raw YUY2 (5 FPS at 720p) when MJPG is requested before the size."""
    import app.camera as camera
    order = []

    class Cap:
        def __init__(self, *a): pass
        def set(self, prop, value): order.append(prop)
        def isOpened(self): return True

    monkeypatch.setattr(camera.cv2, "VideoCapture", Cap)
    camera.opencv_factory(0, "dshow", 1280, 720)()
    assert order.index(cv2.CAP_PROP_FOURCC) > order.index(cv2.CAP_PROP_FRAME_HEIGHT)


def test_workflow_gets_the_processed_frame_rate_not_the_camera_rate(tmp_path):
    oc = make_onecam(tmp_path, FakeClient())
    assert oc.processed_fps() == 8.0  # nothing measured yet
    now = time.monotonic()
    oc.camera._times.extend(now - 1 + i / 30 for i in range(31))
    oc.worker._done_ts.extend(now - 1 + i / 5 for i in range(6))
    assert oc.camera.fps > 25 and oc.processed_fps() == pytest.approx(5.0, abs=0.1)


def test_first_request_and_first_after_a_failure_may_load_the_model(monkeypatch):
    from pathlib import Path

    from app.inference import WorkflowClient
    client = WorkflowClient("http://x", "", Path(__file__).parents[1] / "workflows/onecam_unified.json", timeout=10)
    frame, seen, status = LatestFrame().put(IMG), [], [200, 200, 500, 200, 200]

    def post(url, json, timeout):
        seen.append(timeout[1])
        r = requests.Response()
        r.status_code, r._content = status.pop(0), b'{"outputs": []}'
        return r
    monkeypatch.setattr(client.session, "post", post)
    for ok in (True, True, False, True, True):
        if ok:
            client.run(frame, [], 0.5, 8)
        else:
            with pytest.raises(RuntimeError):
                client.run(frame, [], 0.5, 8)
    assert seen == [90, 10, 10, 90, 10]


def test_result_age_counts_from_capture_so_a_slow_response_is_not_live():
    now = [100.0]
    client = FakeClient()
    w, frames = make_worker(client, clock=lambda: now[0], max_result_age=2.0)
    run = client.run
    client.run = lambda *a: (now.__setitem__(0, now[0] + 9.0), run(*a))[1]  # the server needs 9 s
    frames.put(IMG, ts=100.0)
    w.step(wait=0.01)
    assert w.status == ONLINE and w.live_result() is None
