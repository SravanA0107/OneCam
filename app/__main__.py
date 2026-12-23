import uvicorn

from app.config import load_config
from app.server import create_app


def main() -> None:
    cfg = load_config()

    def leave() -> None:
        server.should_exit = True

    app = create_app(cfg, on_idle=leave)
    app.state.exit = leave
    server = uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="warning",
                                           timeout_graceful_shutdown=3))
    server.run()


if __name__ == "__main__":
    main()
