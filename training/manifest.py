"""List the SHA-256 of every image and label of a dataset, or compare a rebuilt dataset with the recorded list.

    python -m training.manifest --data <folder> --check annotations/dataset_manifest.csv       # as trained
    python -m training.manifest --data <folder> --check annotations/test_split_manifest.csv    # test split as evaluated
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from training.yolo import SPLITS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(data: Path) -> list[tuple[str, str, str, str]]:
    images = [(split, f) for split in SPLITS for f in sorted((data / split / "images").glob("*.jpg"))]
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda x: (x[0], x[1].name, sha(x[1]), sha(data / x[0] / "labels" / f"{x[1].stem}.txt")), images))


def compare(found: list[tuple[str, str, str, str]], recorded: list[tuple[str, str, str, str]]) -> dict[str, int]:
    """Only the splits in the recorded list are compared."""
    splits = {r[0] for r in recorded}
    a, b = ({r[:2]: r[2:] for r in x if r[0] in splits} for x in (recorded, found))
    both = a.keys() & b.keys()
    return {"recorded": len(a), "identical": sum(a[k] == b[k] for k in both),
            "other image": sum(a[k][0] != b[k][0] for k in both), "other label": sum(a[k][1] != b[k][1] for k in both),
            "missing": len(a.keys() - b.keys()), "additional": len(b.keys() - a.keys())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--write", type=Path)
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS, help="only for --write")
    a = ap.parse_args()
    found = rows(a.data)
    if a.write:
        found = [r for r in found if r[0] in a.splits]
        with a.write.open("w", newline="", encoding="utf-8") as out:
            csv.writer(out, lineterminator="\n").writerows([("split", "file", "image_sha256", "label_sha256"), *found])
        return 0
    with a.check.open(encoding="utf-8", newline="") as f:
        result = compare(found, [tuple(r) for r in csv.reader(f)][1:])
    print(result)
    return int(result["identical"] != result["recorded"] or result["additional"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
