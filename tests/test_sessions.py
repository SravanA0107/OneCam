"""Workflow state between frames: engine sessions on the server, session changes in the app. No server needed."""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "deploy/edge"))
import engine_sessions as mod  # noqa: E402
from app.inference import WorkflowClient  # noqa: E402


class FakeEngine:
    def __init__(self):
        self.frames, self.closed = 0, False

    def run(self, runtime_parameters, serialize_results):
        if runtime_parameters.get("boom"):
            raise RuntimeError("boom")
        self.frames += 1
        return self.frames

    def close(self):
        self.closed = True


@pytest.fixture
def sess():
    built, now = [], [0.0]
    s = mod.EngineSessions(lambda spec, key: built.append(FakeEngine()) or built[-1], max_sessions=2,
                           max_idle_s=1.5, clock=lambda: now[0])

    def run(video="v", spec=None, key="k", **inputs):
        image = {"type": "base64", "value": "", "video_metadata": {"video_identifier": video}}
        return s.run(spec or {"a": 1}, {"image": image, "zone": [1], "model_id": "m/1", **inputs}, key)
    return s, run, built, now


def test_session_keeps_one_engine_per_video(sess):
    s, run, built, _ = sess
    assert [run(), run(), run("w"), run()] == [1, 2, 1, 3]
    assert len(built) == 2 and len(s) == 2


@pytest.mark.parametrize("change", [{"spec": {"a": 2}}, {"zone": [2]}, {"model_id": "m/2"}, {"confidence": 0.7}])
def test_changed_settings_drop_state(sess, change):
    s, run, built, _ = sess
    run(), run()
    assert run(**change) == 1 and built[0].closed and len(s) == 1


def test_idle_cap_and_error_drop_state(sess):
    s, run, built, now = sess
    run()
    now[0] = 1.4
    assert run() == 2
    now[0] = 3.0
    assert run() == 1 and built[0].closed  # gap of 1.6 s: an outage
    run("w"), run("x")
    assert len(s) == 2 and built[1].closed  # cap: least recently used closed
    with pytest.raises(RuntimeError):
        run("x", boom=True)
    assert run("x") == 1


def test_api_keys_do_not_share_state(sess):
    _, run, _, _ = sess
    assert run(key="k1") == 1 and run(key="k2") == 1


def test_requests_of_one_session_do_not_overlap():
    active, worst = [0], [0]

    class Slow(FakeEngine):
        def run(self, runtime_parameters, serialize_results):
            active[0] += 1
            worst[0] = max(worst[0], active[0])
            time.sleep(0.02)
            active[0] -= 1

    s = mod.EngineSessions(lambda *_: Slow())
    threads = [threading.Thread(target=s.run, args=({}, {}, "k")) for _ in range(5)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert worst[0] == 1


@pytest.fixture
def client():
    return WorkflowClient("http://x", "", REPO / "workflows/onecam_unified.json")


def test_scene_cut_starts_new_session_but_brightness_and_motion_do_not(client):
    rng = np.random.default_rng(0)
    view = cv2.resize(rng.integers(40, 160, (6, 8, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)
    other = cv2.resize(rng.integers(0, 2, (6, 8, 1), np.uint8) * 255, (1280, 720), interpolation=cv2.INTER_NEAREST)
    client._check_scene(view)
    client._check_scene(cv2.convertScaleAbs(view, alpha=1.3))
    moved = view.copy()
    moved[100:600, 300:700] = 20  # a person-sized dark object walks in
    client._check_scene(moved)
    assert client.session_number == 0
    client._check_scene(cv2.cvtColor(other, cv2.COLOR_GRAY2BGR))
    assert client.session_number == 1
