"""The camera and the Inference server run only during a session that an open page started."""
import threading
import time

import pytest
import requests
from test_app import IMG, FakeClient, LiveServer

from app.camera import OFF, CameraWorker
from app.config import Config
from app.edge import NoServer, WslServer, make_server
from app.frames import LatestFrame
from app.server import OneCam, create_app

PAGE = "page-0001"


class Device:
    """A camera that can be open only once, like a real one."""

    def __init__(self, open_delay=0.0):
        self.opened = self.released = 0
        self.open_delay = open_delay

    @property
    def in_use(self):
        return self.opened - self.released

    def __call__(self):
        time.sleep(self.open_delay)
        assert self.in_use == 0, "camera opened twice"
        self.opened += 1
        return self

    def read(self):
        time.sleep(0.005)
        return True, IMG

    def release(self):
        self.released += 1


class Server:
    def __init__(self):
        self.running, self.starts = False, 0

    def ensure(self):
        self.starts += not self.running
        self.running = True

    def stop(self):
        self.running = False


class Client(FakeClient):
    """Reachable only while the server runs."""

    def __init__(self, server):
        super().__init__()
        self.server = server

    def info(self):
        return {"name": "Fake"} if self.server.running else None

    def run(self, *a):
        time.sleep(0.005)
        if not self.server.running:
            raise ConnectionError("no server")
        return super().run(*a)


def until(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def rig(tmp_path):
    def build(page_timeout=30.0, leave_grace=0.2, open_delay=0.0, exit_after=5.0, first_page=0.0):
        device, server, frames = Device(open_delay), Server(), LatestFrame()
        cfg = Config(zones_file=tmp_path / "z.yaml", inference={"info_poll_s": 0.05}, session={
            "page_timeout_s": page_timeout, "leave_grace_s": leave_grace,
            "exit_after_s": exit_after, "first_page_s": first_page})
        oc = OneCam(cfg, camera=CameraWorker(device, frames), client=Client(server), frames=frames, server=server)
        made.append(oc)
        oc.start()
        return oc, device, server
    made = []
    yield build
    for oc in made:
        oc.stop()


def off(oc, device, server):
    return (device.in_use == 0 and not server.running and not oc.active and oc.camera.status == OFF
            and oc.worker.status == "STOPPED" and oc.frames.latest() is None and not oc.state()["live"])


def test_nothing_runs_until_an_explicit_start(rig):
    oc, device, server = rig()
    oc.heartbeat(PAGE)  # an open page alone is not a start
    time.sleep(0.2)
    assert off(oc, device, server) and device.opened == 0 and server.starts == 0


def test_start_then_stop_releases_everything(rig):
    oc, device, server = rig()
    oc.start_session(PAGE)
    assert until(lambda: oc.state()["live"]) and device.in_use == 1
    oc.stop_session("stopped")
    assert device.in_use == 0  # the camera is already off when Stop returns
    assert until(lambda: off(oc, device, server)) and oc.stop_reason == "stopped"


def test_missing_heartbeats_stop_the_session(rig):
    oc, device, server = rig(page_timeout=0.4)
    oc.start_session(PAGE)
    for _ in range(12):  # alive for three times the timeout while the page reports
        oc.heartbeat(PAGE)
        time.sleep(0.1)
    assert oc.active
    assert until(lambda: off(oc, device, server), 3) and oc.stop_reason == "page closed"


def test_closing_the_tab_stops_soon_but_a_reload_does_not(rig):
    oc, device, server = rig(leave_grace=0.6)
    oc.start_session(PAGE)
    oc.leave(PAGE)
    oc.heartbeat(PAGE)  # reload: the same page id reports again
    time.sleep(1.3)
    assert oc.active and device.opened == 1
    oc.leave(PAGE)
    assert until(lambda: off(oc, device, server), 3)


def test_a_second_open_page_keeps_the_session(rig):
    oc, *_ = rig(leave_grace=0.1)
    oc.start_session(PAGE)
    oc.heartbeat("page-0002")
    oc.leave(PAGE)
    time.sleep(1.0)
    assert oc.active


def test_a_page_that_comes_back_does_not_restart_the_camera(rig):
    oc, device, server = rig(page_timeout=0.2)
    oc.start_session(PAGE)
    assert until(lambda: off(oc, device, server), 3)
    oc.heartbeat(PAGE)
    time.sleep(0.6)
    assert off(oc, device, server) and device.opened == 1


def test_stop_while_the_camera_is_still_opening_does_not_leave_it_on(rig):
    oc, device, server = rig(open_delay=0.5)
    oc.start_session(PAGE)
    time.sleep(0.1)
    oc.stop_session("stopped")
    assert until(lambda: off(oc, device, server)) and device.opened == device.released == 1


def test_repeated_restarts_leak_no_threads_or_devices(rig):
    oc, device, server = rig()
    before = threading.active_count()
    for _ in range(15):
        oc.start_session(PAGE)
        assert until(lambda: oc.state()["live"])
        oc.stop_session("stopped")
    assert until(lambda: off(oc, device, server) and threading.active_count() <= before)
    assert device.opened == device.released == 15


def test_stop_during_a_failing_server_is_quick_and_final(rig):
    oc, device, server = rig()
    server.ensure = lambda: None  # never comes up
    oc.start_session(PAGE)
    time.sleep(0.2)
    assert oc.state()["inference"]["status"] == "STARTING"
    t = time.monotonic()
    oc.stop_session("stopped")
    assert time.monotonic() - t < 1 and until(lambda: off(oc, device, server))


def test_a_crashed_server_is_started_again(rig):
    oc, device, server = rig()
    oc.start_session(PAGE)
    assert until(lambda: oc.state()["live"])
    server.running = False
    assert until(lambda: server.starts == 2 and oc.state()["live"])


def test_app_exit_during_a_session_releases_everything(rig):
    oc, device, server = rig()
    with LiveServer(create_app(oc.cfg, onecam=oc)) as c:
        assert c.post("/api/control", {"action": "start", "page": PAGE}).json()["session"]["active"]
        assert until(lambda: device.in_use == 1)
    assert off(oc, device, server)


def test_app_exits_after_its_last_page_and_not_before(rig):
    oc, device, server = rig(exit_after=0.5, first_page=30.0)
    unused = threading.Event()
    with LiveServer(create_app(oc.cfg, onecam=oc, on_unused=unused.set)) as c:
        assert not unused.wait(1)  # the browser is still loading the first page
        oc.heartbeat(PAGE)
        oc.heartbeat("page-0002")
        oc.start_session(PAGE)
        assert until(lambda: oc.state()["live"])
        oc.leave(PAGE)
        assert not unused.wait(1.2) and oc.active  # the second page is still open
        oc.leave("page-0002")
        assert unused.wait(4)
        assert device.in_use == 0 and until(lambda: off(oc, device, server))
        assert c.post("/api/expect-page", {}).status_code == 409  # the launcher then waits and starts a new app


def test_a_reload_keeps_the_app(rig):
    oc, *_ = rig(exit_after=0.4, leave_grace=0.2)
    unused = threading.Event()
    with LiveServer(create_app(oc.cfg, onecam=oc, on_unused=unused.set)):
        oc.heartbeat(PAGE)
        for _ in range(4):
            oc.leave(PAGE)
            assert not unused.wait(0.35)  # a slow reload: longer than the grace time, shorter than both together
            oc.heartbeat(PAGE)
        oc.leave(PAGE)
        assert unused.wait(3)


def test_app_exits_when_no_page_ever_opens(rig):
    oc, *_ = rig(exit_after=0.2, first_page=0.5)
    unused = threading.Event()
    with LiveServer(create_app(oc.cfg, onecam=oc, on_unused=unused.set)) as c:
        assert c.post("/api/expect-page", {}).json() == {"app": "OneCam"}
        assert unused.wait(3)


def test_http_start_needs_a_page_and_the_stream_ends_with_the_session(rig):
    oc, device, _ = rig()
    with LiveServer(create_app(oc.cfg, onecam=oc)) as c:
        assert c.post("/api/control", {"action": "start"}).status_code == 400
        assert c.get("/stream.mjpg").content == b""  # off: no picture at all
        c.post("/api/control", {"action": "start", "page": PAGE})
        ended = threading.Event()
        threading.Thread(target=lambda: (c.get("/stream.mjpg").content, ended.set()), daemon=True).start()
        assert not ended.wait(0.5)
        c.post("/api/control", {"action": "stop"})
        assert ended.wait(3) and device.in_use == 0


@pytest.mark.parametrize("headers", [{"Origin": "https://example.com"}, {"Host": "evil.example"},
                                     {"Sec-Fetch-Site": "cross-site"}])
def test_other_websites_cannot_start_the_camera(rig, headers):
    oc, device, _ = rig()
    with LiveServer(create_app(oc.cfg, onecam=oc)) as c:
        r = requests.post(f"http://127.0.0.1:{c.port}/api/control", json={"action": "start", "page": PAGE},
                          headers=headers, timeout=5)
        assert r.status_code == 403 and not oc.active and device.opened == 0


def test_only_a_local_server_is_managed(monkeypatch):
    monkeypatch.setattr("app.edge.sys.platform", "win32")
    assert isinstance(make_server("http://127.0.0.1:9001", True), WslServer)
    assert isinstance(make_server("http://127.0.0.1:9001", False), NoServer)
    assert isinstance(make_server("http://192.168.1.5:9001", True), NoServer)
