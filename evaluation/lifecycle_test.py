"""Lifecycle, recovery and resource test with the real camera, GPU and Inference server (Windows).

    python evaluation/lifecycle_test.py --cycles 3 --minutes 3 --out results/lifecycle.json

It runs its own app that stays alive between the cycles, and plays the part of the page: start, heartbeats, stop. Per cycle it checks that the camera and the GPU are released, in
turn after Stop and after the heartbeats just end (a crashed browser). Then it runs for --minutes, kills the Inference
server half way, and records speed, CPU and memory. The camera counts as released when the thread that owns it has ended; the
driver allows one user at a time, so a leaked handle would also make the next cycle fail.
No picture is saved. Close OneCam first.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import requests
import yaml

APP = "http://127.0.0.1:8600"
PAGE = "lifecycle-test"
REPO = Path(__file__).resolve().parents[1]


def camera_in_use() -> bool:
    return not state()["session"]["camera_released"]


def run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()


def gpu_mib() -> int:
    return int(run("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").splitlines()[0])


def app_usage() -> dict:
    ps = ("$p=Get-Process -Id (Get-NetTCPConnection -LocalPort 8600 -State Listen).OwningProcess;"
          "\"$($p.CPU.ToString([cultureinfo]::InvariantCulture)) $([int]($p.PrivateMemorySize64/1MB)) $($p.Threads.Count) $($p.HandleCount)\"")
    cpu, mib, threads, handles = run("powershell", "-NoProfile", "-Command", ps).split()
    return {"cpu_s": float(cpu), "memory_mib": int(mib), "threads": int(threads), "handles": int(handles)}


def server_usage() -> dict:
    out = run("wsl.exe", "-e", "bash", "-c",
              "P=$(pgrep -of 'onecam-inference/bin/uvicorn'); ps -o cputimes=,rss= -p $P").split()
    return {"cpu_s": int(out[0]), "memory_mib": int(out[1]) // 1024} if len(out) == 2 else {}


def state() -> dict:
    return requests.get(f"{APP}/api/state", timeout=5).json()


def wait(condition, seconds: float) -> float | None:
    t = time.time()
    while time.time() - t < seconds:
        if condition():
            return round(time.time() - t, 1)
        time.sleep(0.25)
    return None


class Page:
    def __init__(self) -> None:
        self.open = True
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self) -> None:
        while self.open:
            requests.post(f"{APP}/api/heartbeat", json={"page": PAGE}, timeout=5)
            time.sleep(2)

    def control(self, **body) -> None:
        requests.post(f"{APP}/api/control", json={**body, "page": PAGE}, timeout=30).raise_for_status()


def start_app(folder: str) -> subprocess.Popen:
    cfg = yaml.safe_load((REPO / "configs" / "app.yaml").read_text(encoding="utf-8"))
    cfg["session"]["exit_after_s"] = 3600
    path = Path(folder) / "app.yaml"
    path.write_text(yaml.safe_dump(cfg))
    app = subprocess.Popen([sys.executable, "-m", "app"], cwd=REPO, env={**os.environ, "ONECAM_CONFIG": str(path)})
    for _ in range(60):
        time.sleep(0.5)
        assert app.poll() is None, "the app did not start; is OneCam already running?"
        try:
            state()
            return app
        except requests.RequestException:
            pass
    raise RuntimeError("the app did not start")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "lifecycle.json")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        app = start_app(folder)
        try:
            measure(a)
        finally:
            app.kill()


def measure(a: argparse.Namespace) -> None:
    result: dict = {"idle": {"camera_in_use": camera_in_use(), "gpu_mib": gpu_mib(), "app": app_usage()}, "cycles": []}
    for i in range(a.cycles):
        page = Page()
        t = time.time()
        page.control(action="start")
        camera_s = wait(camera_in_use, 20)
        live_s = wait(lambda: state()["live"], 180) and round(time.time() - t, 1)
        gpu_live = gpu_mib()
        page.open = False
        how = "Stop" if i % 2 == 0 else "heartbeats end"
        t = time.time()
        if how == "Stop":
            page.control(action="stop")
        off_s = wait(lambda: not camera_in_use(), 30) is not None and round(time.time() - t, 1)
        gpu_s = wait(lambda: gpu_mib() < 100, 60) is not None and round(time.time() - t, 1)
        result["cycles"].append({"ended_by": how, "camera_on_s": camera_s, "live_s": live_s, "gpu_mib_live": gpu_live,
                                 "camera_off_s": off_s, "gpu_free_s": gpu_s, "gpu_mib_after": gpu_mib(), "app": app_usage()})
        print(json.dumps(result["cycles"][-1]), flush=True)

    if a.minutes > 0:
        page = Page()
        page.control(action="start")
        wait(lambda: state()["live"], 180)
        time.sleep(5)
        t0, rows, killed, recovery_s = time.time(), [], None, None
        while time.time() - t0 < 60 * a.minutes:
            if killed is None and time.time() - t0 > 30 * a.minutes:
                run("wsl.exe", "-e", "pkill", "-KILL", "-f", "onecam-inference/bin/uvicorn")
                killed = time.time()
                time.sleep(1)
                down = state()
                recovery_s = wait(lambda: state()["live"], 180) and round(time.time() - killed, 1)
                time.sleep(5)
            s = state()
            rows.append({"t_s": round(time.time() - t0, 1), "server_run": 1 + (killed is not None), "live": s["live"],
                         "fps": s["inference"]["fps"], "latency_ms": s["inference"]["latency_ms"], "gpu_mib": gpu_mib(),
                         "app": app_usage(), "server": server_usage()})
            time.sleep(5)
        page.control(action="stop")
        page.open = False
        first = [r for r in rows if r["server_run"] == 1]
        span = first[-1]["t_s"] - first[0]["t_s"]
        cpu = lambda who: round((first[-1][who]["cpu_s"] - first[0][who]["cpu_s"]) / span, 2)  # noqa: E731
        result["run"] = {
            "minutes": a.minutes, "fps_median": statistics.median(r["fps"] for r in rows),
            "latency_ms_median": statistics.median(r["latency_ms"] for r in rows if r["latency_ms"]),
            "cpu_cores_app": cpu("app"), "cpu_cores_server": cpu("server"),
            "live_right_after_server_kill": down["live"], "recovery_s": recovery_s, "samples": rows}
        result["after"] = {"gpu_free_s": wait(lambda: gpu_mib() < 100, 60), "camera_in_use": camera_in_use(), "app": app_usage()}
        print(json.dumps({**{k: v for k, v in result["run"].items() if k != "samples"}, "after": result["after"],
                          "first": rows[0], "last": rows[-1]}, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
