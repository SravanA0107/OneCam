"""Start_OneCam.bat: starts the app in the background unless it is running, and opens its page.

The app is not a child that has to be stopped: it exits by itself after its last page has closed (app/server.py).
"""
from __future__ import annotations

import subprocess
import sys
import time
import webbrowser

import requests

from app.config import REPO_ROOT, load_config

LOG = REPO_ROOT / "runtime" / "logs" / "app.log"
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def ask_running(url: str) -> str:
    """Tell a running app that a page is about to open: 'ready', 'closing', 'none' or 'other' (not OneCam)."""
    try:
        r = requests.post(f"{url}/api/expect-page", timeout=5)
        body = r.json()
    except requests.ConnectionError:
        return "none"
    except (requests.RequestException, ValueError):
        return "other"
    if not isinstance(body, dict) or body.get("app") != "OneCam":
        return "other"
    return "ready" if r.status_code == 200 else "closing"


def start_app() -> subprocess.Popen:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("w") as out:
        return subprocess.Popen([sys.executable, "-m", "app"], cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=out, creationflags=_HIDDEN)


def launch(url: str, timeout_s: float = 60.0) -> None:
    """Return when the app is ready for its page; raise RuntimeError if it cannot be started."""
    proc, end = None, time.monotonic() + timeout_s
    while time.monotonic() < end:
        status = ask_running(url)
        if status == "ready":
            return
        if status == "other":
            raise RuntimeError(f"{url} is used by another program. Close it, or change server.port in configs/app.yaml.")
        if status == "none":  # 'closing': wait until the previous app is gone
            if proc is None:
                proc = start_app()
            elif proc.poll() is not None:
                raise RuntimeError(f"OneCam ended while starting:\n\n{LOG.read_text(errors='replace')[-2000:]}")
        time.sleep(0.3)
    if proc is not None:
        proc.kill()
    raise RuntimeError(f"OneCam did not start within {timeout_s:.0f} s. See {LOG}.")


def main() -> int:
    try:
        cfg = load_config()
        url = f"http://{cfg.host}:{cfg.port}"
        print("Starting OneCam...")
        launch(url)
    except Exception as e:  # noqa: BLE001
        print(f"\nOneCam could not be started: {e}\n")
        return 1
    print(f"Opening {url}  (OneCam shuts down when its last tab is closed)")
    if not webbrowser.open(url):
        print(f"\nThe browser could not be opened. Open {url} yourself within a minute.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
