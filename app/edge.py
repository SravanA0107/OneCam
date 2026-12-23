"""Starts and stops the local Inference server (WSL2), so it only runs while a session needs it."""
from __future__ import annotations

import logging
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger("onecam.edge")
SCRIPT = Path(__file__).resolve().parent.parent / "deploy" / "edge" / "start_edge_server.sh"
LOCAL = ("127.0.0.1", "localhost")
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class NoServer:
    """The Inference server is managed by someone else (remote URL, or `manage_server: false`)."""

    def ensure(self) -> None:
        pass

    def stop(self) -> None:
        pass


class WslServer:
    """Owns the server through a pipe: the server runs until its stdin closes. stop() closes it, and Windows does the same
    if this app crashes or is killed. So no process is ever searched by name, and other servers in WSL2 are safe."""

    def __init__(self, script: Path = SCRIPT) -> None:
        self.script = script
        self._proc: subprocess.Popen | None = None
        self._fails = 0
        self._lock = threading.Lock()

    def ensure(self) -> None:
        """Start the server unless the one we started is still there."""
        with self._lock:
            if self._proc is not None:
                if self._proc.poll() is None:
                    return
                code, self._proc = self._proc.returncode, None
                self._fails += 1
                raise RuntimeError(f"the Inference server ended (exit code {code}, attempt {self._fails}); "
                                   "see runtime/logs/app.log")
            path = subprocess.run(["wsl.exe", "-e", "wslpath", "-a", str(self.script).replace("\\", "/")],
                                  capture_output=True, text=True, timeout=60, creationflags=_HIDDEN,
                                  stdin=subprocess.DEVNULL).stdout.strip()
            if not path:
                raise RuntimeError("WSL2 is not available")
            self._proc = subprocess.Popen(["wsl.exe", "-e", "bash", path, "--owned"], creationflags=_HIDDEN,
                                          stdin=subprocess.PIPE)

    def stop(self) -> None:
        with self._lock:
            proc, self._proc, self._fails = self._proc, None, 0
            if proc is None:
                return
            proc.stdin.close()
            try:
                proc.wait(20)  # the script gives the server 8 s, then kills it
            except subprocess.TimeoutExpired:
                log.warning("Inference server did not stop in time")
                proc.kill()


def make_server(url: str, managed: bool):
    local = urlparse(url).hostname in LOCAL and sys.platform == "win32"
    return WslServer() if managed and local else NoServer()
