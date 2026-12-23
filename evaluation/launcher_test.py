"""Start_OneCam.bat from launch to the last closed tab, with a real browser, camera, GPU and WSL2 (Windows).

    pip install playwright        (no browser download needed: it drives the installed Chrome)
    python evaluation/launcher_test.py --out results/launcher.json

The launcher opens a separate Chrome window with a temporary profile. Each scenario ends the session in another way and then
waits until nothing of OneCam is left: app process, camera, wsl.exe, the processes inside WSL2 and GPU memory. Then it opens
the camera itself, which fails if anything still holds it. Another process in WSL2, named like an Inference server, must survive all of it.
Close OneCam first. No picture is saved.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import requests
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from app.config import load_config  # noqa: E402

APP = "http://127.0.0.1:8600"
CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe"
CDP_PORT = 9333
SERVER = "onecam-inference/bin/uvicorn"  # only OneCam's own server


def run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()


def windows_processes(name: str, pattern: str) -> list[int]:
    ps = f"Get-CimInstance Win32_Process -Filter \"Name like '{name}'\" | ? {{ $_.CommandLine -match '{pattern}' }} | % ProcessId"
    return [int(p) for p in run("powershell", "-NoProfile", "-Command", ps).split()]


def app_processes() -> list[int]:
    return windows_processes("python%", r"-m app(\.launch)?\s*$")


def wsl_clients() -> list[int]:
    return windows_processes("wsl%", r"start_edge_server\.sh")


def linux_processes() -> list[str]:
    lines = run("wsl.exe", "-e", "ps", "-eo", "pid,args").splitlines()
    return [x.strip() for x in lines if SERVER in x or "start_edge_server.sh --owned" in x]


def gpu_mib() -> int:
    return int(run("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").splitlines()[0])


def camera_in_use() -> bool:
    try:
        return not state()["session"]["camera_released"]
    except requests.RequestException:
        return False  # no app process, no open device


def camera_is_free() -> bool:
    """DirectShow gives the camera to one program at a time. The picture is dropped."""
    camera = cv2.VideoCapture(load_config().camera["index"], cv2.CAP_DSHOW)
    try:
        return camera.isOpened() and camera.read()[0]
    finally:
        camera.release()


def state() -> dict:
    return requests.get(f"{APP}/api/state", timeout=5).json()


def live() -> bool:
    try:
        return state()["live"]
    except requests.RequestException:
        return False


def wait(condition, seconds: float, since: float | None = None) -> float:
    start = time.time()
    while time.time() - start < seconds:
        if condition():
            return round(time.time() - (since or start), 1)
        time.sleep(0.2)
    raise AssertionError(f"not reached within {seconds} s: {condition}")


class Browser:
    """The Chrome that the launcher opens through the BROWSER variable, as it would open the default browser."""

    def __init__(self, play, profile: str) -> None:
        self.play, self.profile, self.cdp = play, profile, None
        self.env = {**os.environ, "BROWSER": f'"{CHROME}" --user-data-dir="{Path(profile).as_posix()}" --no-first-run --no-default-browser-check '
                                             f"--disable-extensions --disable-sync --window-position=-20000,0 "
                                             f"--remote-debugging-port={CDP_PORT} %s &"}

    def launch(self) -> None:
        r = subprocess.run(["cmd", "/c", str(REPO / "Start_OneCam.bat")], env=self.env, timeout=90, cwd=tempfile.gettempdir(),
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert r.returncode == 0, "launcher failed"

    def open(self, tabs: int = 1):
        """Launch and return the OneCam tabs."""
        self.launch()

        def ready() -> bool:
            try:
                requests.get(f"http://127.0.0.1:{CDP_PORT}/json/version", timeout=1)
                return True
            except requests.RequestException:
                return False
        if self.cdp is None:
            wait(ready, 30)
            self.cdp = self.play.chromium.connect_over_cdp(f"http://127.0.0.1:{CDP_PORT}")
            self.blank = self.cdp.contexts[0].new_page()  # so that closing the last OneCam tab does not end the browser
        pages = lambda: [p for p in self.cdp.contexts[0].pages if p.url.startswith(APP)]  # noqa: E731
        end = time.time() + 15
        while len(pages()) < tabs and time.time() < end:
            self.blank.wait_for_timeout(200)
        assert len(pages()) == tabs, [p.url for p in self.cdp.contexts[0].pages]
        for p in pages():
            p.wait_for_selector("#startBtn", state="attached")
        return pages()

    def crash(self) -> None:
        for pid in windows_processes("chrome%", Path(self.profile).name):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


def start_camera(tab) -> float:
    tab.click("#startBtn")
    t = time.time()
    wait(live, 90)
    assert camera_in_use() and gpu_mib() > 300 and linux_processes()
    return round(time.time() - t, 1)


def all_gone(since: float) -> dict:
    """Seconds after `since` until each part was gone."""
    checks = {"camera": lambda: not camera_in_use(), "gpu": lambda: gpu_mib() < 100, "app": lambda: not app_processes(),
              "wsl_client": lambda: not wsl_clients(), "wsl_server": lambda: not linux_processes()}
    out = {}
    while len(out) < len(checks) and time.time() - since < 60:
        out.update({k: round(time.time() - since, 1) for k, f in checks.items() if k not in out and f()})
    assert len(out) == len(checks), f"left over: {set(checks) - set(out)}"
    assert camera_is_free(), "something still holds the camera"
    return out


def refresh_and_two_tabs(b: Browser) -> dict:
    tab = b.open()[0]
    assert not camera_in_use() and not linux_processes(), "nothing may run before Start"
    out, pid = {"live_s": start_camera(tab)}, app_processes()
    for _ in range(3):
        tab.reload()
        time.sleep(1)
    tab.goto("about:blank")  # a slow reload
    time.sleep(2)
    tab.goto(APP)
    time.sleep(10)
    assert app_processes() == pid and live() and state()["session"]["active"], "a refresh must not end the session"
    second = [p for p in b.open(tabs=2) if p is not tab][0]
    tab = [p for p in b.cdp.contexts[0].pages if p.url.startswith(APP) and p is not second][0]
    tab.close()
    time.sleep(10)
    assert app_processes() == pid and live(), "the second tab must keep the session"
    second.close()
    return {**out, "gone_s": all_gone(time.time())}


def browser_crash(b: Browser) -> dict:
    out = {"live_s": start_camera(b.open()[0])}
    b.crash()
    return {**out, "gone_s": all_gone(time.time())}


def closed_while_starting(b: Browser) -> dict:
    tab = b.open()[0]
    tab.click("#startBtn")
    time.sleep(4)
    assert not live() and linux_processes()
    tab.close()
    return {"gone_s": all_gone(time.time())}


def app_killed_then_launched_again(b: Browser) -> dict:
    out = {"live_s": start_camera(b.open()[0])}
    for pid in app_processes():
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    out["gone_s"] = all_gone(time.time())
    tabs = b.open(tabs=2)  # the old tab is still there and connects again
    time.sleep(3)
    assert not camera_in_use(), "a new app must not turn the camera on by itself"
    for t in tabs:
        t.close()
    out["gone_after_second_launch_s"] = all_gone(time.time())
    return out


def launched_again_while_closing(b: Browser) -> dict:
    results = []
    for delay in (3.5, 7.5, 8.5):  # before, around and during the exit of the first app
        tab = b.open()[0]
        tab.close()
        time.sleep(delay)
        tab = b.open()[0]
        time.sleep(7)
        assert requests.get(f"{APP}/health", timeout=5).ok, delay
        tab.close()
        results.append(all_gone(time.time())["app"])
    return {"app_gone_s": results}


SCENARIOS = [refresh_and_two_tabs, browser_crash, closed_while_starting, app_killed_then_launched_again,
             launched_again_while_closing]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="name of one scenario")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    wait(lambda: not app_processes(), 75)  # an app without a page ends after a minute
    other = subprocess.Popen(["wsl.exe", "-e", "bash", "-c", "exec -a 'uvicorn serve_app:app' sleep 3600"], stdin=subprocess.DEVNULL)
    results = {}
    try:
        for scenario in SCENARIOS:
            if a.only and a.only != scenario.__name__:
                continue
            with tempfile.TemporaryDirectory(prefix="onecam-chrome-", ignore_cleanup_errors=True) as profile, sync_playwright() as play:
                b = Browser(play, profile)
                try:
                    results[scenario.__name__] = scenario(b)
                finally:
                    b.crash()
            assert other.poll() is None, "an unrelated WSL2 process was stopped"
            print(scenario.__name__, json.dumps(results[scenario.__name__]), flush=True)
    finally:
        other.kill()
        run("wsl.exe", "-e", "pkill", "-xf", "uvicorn serve_app:app 3600")
    results["unrelated_wsl_process_survived"] = True
    if a.out:
        a.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
