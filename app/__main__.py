import os
import threading
import time

import uvicorn

from app.config import load_config
from app.server import create_app

EXIT_LIMIT_S = 40  # a hanging camera driver must not keep the process alive


def main() -> None:
    cfg = load_config()

    def force_exit() -> None:
        time.sleep(EXIT_LIMIT_S)
        os._exit(1)  # Windows then closes the camera, and the Inference server sees its pipe close

    def leave() -> None:
        threading.Thread(target=force_exit, daemon=True).start()
        server.should_exit = True

    server = uvicorn.Server(uvicorn.Config(create_app(cfg, on_unused=leave), host=cfg.host, port=cfg.port,
                                           log_level="warning", timeout_graceful_shutdown=3))
    server.run()


if __name__ == "__main__":
    main()
