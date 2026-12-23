"""Configuration: configs/app.yaml plus secrets/URLs from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8600
    camera: dict[str, Any] = field(default_factory=dict)
    inference: dict[str, Any] = field(default_factory=dict)
    session: dict[str, Any] = field(default_factory=dict)
    metrics_window: int = 30
    zones_file: Path = REPO_ROOT / "configs" / "zones.yaml"
    inference_url: str = "http://127.0.0.1:9001"
    api_key: str = ""
    workflow_path: Path | None = None


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_workflow(inf: dict[str, Any]) -> Path:
    path = _resolve(inf.get("workflow", "workflows/onecam_unified.json"))
    if not path.exists():
        raise FileNotFoundError(f"Workflow specification not found: {path}")
    return path


def load_config(path: str | Path | None = None) -> Config:
    load_dotenv(REPO_ROOT / ".env")
    path = _resolve(path or os.environ.get("ONECAM_CONFIG", "configs/app.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    srv = raw.get("server", {})
    inf = raw.get("inference", {})
    return Config(
        host=srv.get("host", "127.0.0.1"),
        port=int(srv.get("port", 8600)),
        camera=raw.get("camera", {}),
        inference=inf,
        session=raw.get("session") or {},
        metrics_window=int(raw.get("metrics", {}).get("window", 30)),
        zones_file=_resolve(raw.get("zones_file", "configs/zones.yaml")),
        inference_url=os.environ.get("INFERENCE_URL", "http://127.0.0.1:9001").rstrip("/"),
        api_key=os.environ.get("ROBOFLOW_API_KEY", ""),
        workflow_path=resolve_workflow(inf),
    )
