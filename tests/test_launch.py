"""The launcher with real app processes: no camera, GPU or browser, because no page starts a session."""
import hashlib
import http.server
import json
import socket
import threading
import time

import pytest
import requests
import yaml

from app import launch
from app.config import REPO_ROOT, load_config

PAGE = {"page": "launch-test"}


@pytest.fixture
def url(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "app.yaml").read_text(encoding="utf-8"))
    cfg["server"]["port"] = port
    cfg["session"] = {"page_timeout_s": 1.5, "leave_grace_s": 0.3, "exit_after_s": 0.5, "first_page_s": 20}
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ONECAM_CONFIG", str(tmp_path / "app.yaml"))
    monkeypatch.setattr(launch, "LOG", tmp_path / "logs" / "app.log")
    started, real = [], launch.start_app
    monkeypatch.setattr(launch, "start_app", lambda: started.append(real()) or started[-1])
    yield f"http://127.0.0.1:{port}", started
    for p in started:
        p.kill()


def test_launch_then_last_page_closes_then_launch_again(url):
    url, started = url
    launch.launch(url)
    launch.launch(url)  # a second double-click uses the same app
    assert len(started) == 1
    requests.post(f"{url}/api/heartbeat", json=PAGE, timeout=5)
    requests.post(f"{url}/api/leave", json=PAGE, timeout=5)
    assert started[0].wait(10) == 0
    launch.launch(url)
    assert len(started) == 2
    requests.post(f"{url}/api/heartbeat", json=PAGE, timeout=5)  # then silence: the browser crashed
    assert started[1].wait(10) == 0


def test_a_launch_during_shutdown_waits_for_a_new_app(url, monkeypatch):
    url, started = url
    launch.launch(url)
    answers = iter(["closing", "closing"])
    real = launch.ask_running
    monkeypatch.setattr(launch, "ask_running", lambda u: next(answers, None) or real(u))
    started[0].kill()
    launch.launch(url)
    assert len(started) == 2


def test_another_program_on_the_port_is_reported_and_left_alone():
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.raises(RuntimeError, match="another program"):
        launch.launch(f"http://127.0.0.1:{server.server_port}")
    server.shutdown()


def test_an_app_that_cannot_start_is_reported_with_its_error(url, monkeypatch):
    monkeypatch.setenv("ONECAM_CONFIG", "missing.yaml")
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="missing.yaml"):
        launch.launch(url[0])
    assert time.monotonic() - t < 30


def test_main_opens_the_default_browser(url, monkeypatch):
    opened = []
    monkeypatch.setattr(launch.webbrowser, "open", lambda u: opened.append(u) or True)
    assert launch.main() == 0 and opened == [url[0]]


def test_the_configured_model_is_the_complete_package_in_this_repository():
    model = load_config().inference["workflow_inputs"]["model_id"]
    assert model == "models/onecam-v4"
    folder = REPO_ROOT / model
    classes = (folder / "class_names.txt").read_text().split()
    assert set(classes) == {"background_class83422", "person", "barcode", "clean_hand", "dirty_hand", "dirt_mark"}
    assert json.loads((folder / "model_config.json").read_text())["model_architecture"] == "rfdetr"
    weights = (folder / "weights.pth").read_bytes()
    assert len(weights) > 1_000_000, "Git LFS pointer: run git lfs pull"
    assert hashlib.sha256(weights).hexdigest() == "47f8af5db0a8287e782a16ff606c99df48af1eccc33150f9d0386f6ca0326e65"
