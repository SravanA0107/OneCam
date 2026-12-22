"""Copy workflows/onecam_unified.json to the private Workflow on Roboflow, then read it back and compare.

    python scripts/sync_workflow.py --id <workflow document id>            # update and compare
    python scripts/sync_workflow.py --check                                # compare only
"""
import argparse
import json
from pathlib import Path

import requests
from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[1]


def specification(config: str | dict) -> dict:
    config = json.loads(config) if isinstance(config, str) else config
    return config.get("specification", config)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id")
    ap.add_argument("--slug", default="onecam-unified-industrial-vision")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not (a.check or a.id):
        ap.error("--id is needed to update")
    env = dotenv_values(REPO / ".env")
    base = f"https://api.roboflow.com/{env['ROBOFLOW_WORKSPACE']}"
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {env['ROBOFLOW_API_KEY']}"  # a header, never the URL
    local = specification((REPO / "workflows/onecam_unified.json").read_text(encoding="utf-8"))
    if not a.check:
        session.post(f"{base}/updateWorkflow", timeout=60, json={
            "id": a.id, "name": "OneCam Unified Industrial Vision", "url": a.slug,
            "config": json.dumps({"specification": local})}).raise_for_status()
    r = session.get(f"{base}/workflows/{a.slug}", timeout=60)
    r.raise_for_status()
    saved = specification(r.json()["workflow"]["config"])
    print(f"{len(saved['steps'])} steps; identical to the repository: {saved == local}")


if __name__ == "__main__":
    main()
