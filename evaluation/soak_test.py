"""Soak / fault-injection test against the RUNNING OneCam app (deploy/start.ps1 first).

Polls /api/state and nvidia-smi every --interval seconds for --minutes, optionally killing the Roboflow
Inference server (WSL2) at --kill-at minutes and restarting it --down-for seconds later, and records:
  * inference FPS / latency over time, frames processed, error count;
  * the app's inference status during the outage (must be OFFLINE, never stale "live" detections);
  * time to recover after the server returns;
  * GPU memory (MiB) trend, to show memory is stable over continuous operation.
No camera frames are saved.

    python evaluation/soak_test.py --minutes 15 --kill-at 5 --down-for 40 --out results/soak.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]


def gpu_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0])
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="http://127.0.0.1:8600")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--kill-at", type=float, default=None, help="minutes; kill the inference server then")
    ap.add_argument("--down-for", type=float, default=40)
    ap.add_argument("--edge-script", default=str(REPO / "deploy" / "edge" / "start_edge_server.sh"))
    ap.add_argument("--out", type=Path, default=REPO / "results" / "soak.json")
    a = ap.parse_args()
    t0, rows, killed, restarted = time.time(), [], None, None
    while (time.time() - t0) / 60 < a.minutes:
        el = (time.time() - t0) / 60
        if a.kill_at is not None and killed is None and el >= a.kill_at:
            subprocess.run(["wsl.exe", "-e", "pkill", "-f", "uvicorn serve_app:app"], timeout=30)
            time.sleep(3)  # let the process actually exit before the first "down" sample
            killed = time.time()
        if killed and restarted is None and time.time() - killed >= a.down_for:
            wsl_path = subprocess.run(["wsl.exe", "-e", "wslpath", "-a", a.edge_script.replace("\\", "/")],
                                      capture_output=True, text=True).stdout.strip()
            subprocess.Popen(["wsl.exe", "-e", "bash", wsl_path], creationflags=0x08000000)  # CREATE_NO_WINDOW
            restarted = time.time()
        try:
            s = requests.get(f"{a.app}/api/state", timeout=5).json()
            inf = s.get("inference", {})
            rows.append({"t_s": round(time.time() - t0, 1), "camera": s.get("camera", {}).get("status"),
                         "inference": inf.get("status"), "live": s.get("live"), "fps": inf.get("fps"),
                         "latency_ms": inf.get("latency_ms"), "frames": inf.get("frames_processed"),
                         "zone_status": s.get("zone_status"), "people": s.get("people"), "gpu_mib": gpu_mib(),
                         "phase": "down" if killed and not restarted else ("recovering" if restarted else "normal")})
        except Exception as e:
            rows.append({"t_s": round(time.time() - t0, 1), "app_error": str(e)[:120], "gpu_mib": gpu_mib()})
        time.sleep(a.interval)
    normal = [r for r in rows if r.get("phase") == "normal" and r.get("inference") == "ONLINE"]
    down = [r for r in rows if r.get("phase") == "down"]
    rec = [r for r in rows if r.get("phase") == "recovering"]
    recovered = next((r for r in rec if r.get("inference") == "ONLINE" and r.get("live")), None)
    gpu = [r["gpu_mib"] for r in rows if r.get("gpu_mib") and r.get("phase") != "down"]
    summary = {
        "duration_min": round((time.time() - t0) / 60, 1), "samples": len(rows),
        "normal_fps_median": statistics.median([r["fps"] for r in normal if r.get("fps")]) if normal else None,
        "normal_latency_ms_median": statistics.median([r["latency_ms"] for r in normal if r.get("latency_ms")]) if normal else None,
        "outage_samples": len(down),
        "outage_never_live": all(not r.get("live") for r in down) if down else None,
        "outage_statuses": sorted({str(r.get("inference")) for r in down}),
        "recovery_s_after_restart": round(recovered["t_s"] - (restarted - t0), 1) if recovered and restarted else None,
        "gpu_mib_min_max": [min(gpu), max(gpu)] if gpu else None,
        "app_errors": sum(1 for r in rows if "app_error" in r),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "samples": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
