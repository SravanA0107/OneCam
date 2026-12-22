"""Safety-zone polygons persisted in configs/zones.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_ZONE = {"name": "safety_zone", "label": "Safety zone",
                "points": [[380, 260], [900, 260], [1040, 719], [240, 719]]}


def validate_points(points, width: int = 1280, height: int = 720) -> list[list[int]]:
    pts = [[int(round(float(x))), int(round(float(y)))] for x, y in points]
    if len(pts) < 3:
        raise ValueError("A zone needs at least 3 points")
    return [[min(max(x, 0), width - 1), min(max(y, 0), height - 1)] for x, y in pts]


def load_zones(path: Path) -> dict:
    if not Path(path).exists():
        return {"frame_size": [1280, 720], "zones": [dict(DEFAULT_ZONE)]}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    w, h = data.get("frame_size", [1280, 720])
    zones = data.get("zones") or [dict(DEFAULT_ZONE)]
    for z in zones:
        z["points"] = validate_points(z["points"], w, h)
    return {"frame_size": [w, h], "zones": zones}


def safety_zone(data: dict) -> dict:
    for z in data["zones"]:
        if z.get("name") == "safety_zone":
            return z
    return data["zones"][0]


def save_zones(path: Path, data: dict) -> None:
    header = ("# Safety zone polygon in pixel coordinates of the 1280x720 camera frame.\n"
              "# Edit from the UI (\"Edit zone\") or by hand.\n")
    body = {"frame_size": list(data["frame_size"]),
            "zones": [{"name": z["name"], "label": z.get("label", z["name"]),
                       "points": [list(p) for p in z["points"]]} for z in data["zones"]]}
    tmp = Path(path).with_suffix(".yaml.tmp")
    tmp.write_text(header + yaml.safe_dump(body, sort_keys=False, default_flow_style=None),
                   encoding="utf-8")
    tmp.replace(path)
