"""The upload script and the recorded annotations, without network access: no test here contacts Roboflow.

The tests with the real client are skipped unless the `roboflow` package is installed; it then talks to a local stub."""
import csv
import json
import re
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from training import manifest, upload_dataset
from training.yolo import CLASSES, SPLITS

ANNOTATIONS = Path(__file__).resolve().parents[1] / "annotations"
KEY = "test-key"
LABELS = {"train/a": "3 0.5 0.5 0.2 0.2\n4 0.5 0.5 0.1 0.1\n", "train/empty": "", "valid/b": "0 0.5 0.5 1 1\n",
          "test/c": "1 0.2 0.2 0.1 0.1\n"}


@pytest.fixture
def data(tmp_path, monkeypatch):
    for name, label in LABELS.items():
        split, stem = name.split("/")
        for folder in ("images", "labels"):
            (tmp_path / "set" / split / folder).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "set" / split / "images" / f"{stem}.jpg"), np.zeros((50, 100, 3), np.uint8))
        (tmp_path / "set" / split / "labels" / f"{stem}.txt").write_text(label)
    monkeypatch.setattr(upload_dataset, "CONFIG", SimpleNamespace(api_key=KEY))
    monkeypatch.setattr(upload_dataset.time, "sleep", lambda s: None)
    return tmp_path / "set"


class FakeApi:
    """The two functions of roboflow.adapters.rfapi that the script uses."""

    def __init__(self, fail=lambda call, name, n: False):
        self.fail, self.calls, self.images, self.labels, self.lock = fail, Counter(), {}, {}, threading.Lock()

    def _count(self, call, name):
        with self.lock:
            self.calls[call, name] += 1
            n = self.calls[call, name]
        if self.fail(call, name, n):
            raise RuntimeError(f"429 for https://api.example/?api_key={KEY}")

    def upload_image(self, api_key, project_url, image_path, split="train", batch_name=None):
        assert (api_key, project_url, batch_name) == (KEY, "project", "set")
        name = Path(image_path).name
        self._count("image", name)
        self.images[f"id-{name}"] = split
        return {"success": True, "id": f"id-{name}"}

    def save_annotation(self, api_key, project_url, annotation_name, annotation_string, image_id, overwrite=False,
                        add_to_dataset=None):
        assert (api_key, project_url, overwrite, add_to_dataset) == (KEY, "project", True, True)
        self._count("label", annotation_name)
        self.labels[image_id] = annotation_string
        return {"success": True}


def run(monkeypatch, data, api):
    package, adapters = ModuleType("roboflow"), ModuleType("roboflow.adapters")
    package.adapters, adapters.rfapi = adapters, api
    monkeypatch.setitem(sys.modules, "roboflow", package)
    monkeypatch.setitem(sys.modules, "roboflow.adapters", adapters)
    return upload_dataset.main(["--project", "project", "--data", str(data), "--workers", "4"])


def test_dry_run_needs_no_key_package_or_network_and_writes_nothing(data, monkeypatch, capsys):
    monkeypatch.setattr(upload_dataset, "CONFIG", None)
    monkeypatch.setitem(sys.modules, "roboflow", None)  # an import would fail
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("network access"))
    before = sorted(data.parent.rglob("*"))
    assert upload_dataset.main(["--data", str(data), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "train {'dirt_mark': 1, 'dirty_hand': 1, 'images': 2, 'images without objects': 1}" in out
    assert "nothing was sent; 4 ready, 0 unusable" in out and sorted(data.parent.rglob("*")) == before


@pytest.mark.parametrize("label", ["7 0.5 0.5 0.1 0.1\n", "0 0.9 0.5 0.4 0.1\n", "0 0.5 0.5 0 0.1\n", "0 0.5\n", None])
def test_dry_run_reports_unusable_labels(data, capsys, label):
    file = data / "train/labels/a.txt"
    file.unlink() if label is None else file.write_text(label)
    assert upload_dataset.main(["--data", str(data), "--dry-run"]) == 1
    assert "3 ready, 1 unusable: [('train/a.jpg'" in capsys.readouterr().out


def test_upload_keeps_splits_and_sends_empty_images_as_null_annotations(data, monkeypatch):
    api = FakeApi()
    assert run(monkeypatch, data, api) == 0
    assert api.images == {"id-a.jpg": "train", "id-empty.jpg": "train", "id-b.jpg": "valid", "id-c.jpg": "test"}
    assert re.findall("<name>(.*?)</name>", api.labels["id-a.jpg"]) == ["dirty_hand", "dirt_mark"]
    assert "<object>" not in api.labels["id-empty.jpg"] and "<width>100</width>" in api.labels["id-empty.jpg"]


def test_a_second_run_sends_only_what_is_missing(data, monkeypatch, capsys):
    api = FakeApi(lambda call, name, n: name == "b.jpg")
    assert run(monkeypatch, data, api) == 1
    out = capsys.readouterr().out
    assert "1 failed" in out and KEY not in out and api.calls["image", "b.jpg"] == upload_dataset.ATTEMPTS
    again = FakeApi()
    assert run(monkeypatch, data, again) == 0 and list(again.images) == ["id-b.jpg"]
    last = FakeApi()
    assert run(monkeypatch, data, last) == 0 and not last.calls


def test_a_failed_label_is_retried_and_never_logged_as_done(data, monkeypatch):
    api = FakeApi(lambda call, name, n: call == "label" and name == "a.xml" and n < 3)
    assert run(monkeypatch, data, api) == 0
    assert api.calls["label", "a.xml"] == 3 and "id-a.jpg" in api.labels
    log = [json.loads(line) for line in (data.parent / "uploaded_project.jsonl").read_text().splitlines()]
    assert sorted(x["file"] for x in log) == ["test/c.jpg", "train/a.jpg", "train/empty.jpg", "valid/b.jpg"]


def test_the_real_client_sends_the_expected_requests(data, monkeypatch):
    rfapi = pytest.importorskip("roboflow.adapters.rfapi")
    requests = []

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            url, body = urlparse(self.path), self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((url.path, {k: v[0] for k, v in parse_qs(url.query).items()}, body))
            name = re.search(rb'name="name"\r\n\r\n(.*?)\r\n', body)
            answer = json.dumps({"success": True, "id": f"id-{name[1].decode()}" if name else "saved"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(rfapi, "API_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        jobs = upload_dataset.pending(data, set())
        assert upload_dataset.upload(rfapi, "project", data, jobs, data.parent / "log.jsonl", 2) == 0
    finally:
        server.shutdown()
        server.server_close()
    images = [r for r in requests if r[0] == "/dataset/project/upload"]
    labels = {r[0].rsplit("/", 1)[1]: r for r in requests if r[0].startswith("/dataset/project/annotate/")}
    assert len(images) == 4 and set(labels) == {"id-a.jpg", "id-empty.jpg", "id-b.jpg", "id-c.jpg"}
    splits = {re.search(rb'name="name"\r\n\r\n(.*?)\r\n', body)[1]: re.search(rb'name="split"\r\n\r\n(.*?)\r\n', body)[1]
              for _, _, body in images}
    assert splits == {b"a.jpg": b"train", b"empty.jpg": b"train", b"b.jpg": b"valid", b"c.jpg": b"test"}
    _, query, body = labels["id-a.jpg"]
    assert query["name"] == "a.xml" and query["overwrite"] == query["addToDataset"] == "true"
    assert "<name>dirty_hand</name>" in json.loads(body)["annotationFile"]


# -- recorded annotations --
def recorded(name):
    return json.loads((ANNOTATIONS / name).read_text(encoding="utf-8"))


def test_every_recorded_photo_has_a_credit_and_valid_boxes():
    sizes = {"hand_photos.json": 1109, "hand_photos_added_to_test.json": 154, "closeups.json": 437, "reserved_photos.json": 51}
    for file, n in sizes.items():
        photos = recorded(file)
        assert len({p["name"] for p in photos}) == len(photos) == n
        for p in photos:
            assert p["creator"] and p["license"] and p["page"].startswith("https://")
            for c, *box in p.get("boxes") or p.get("yolo") or []:
                assert c in range(len(CLASSES)) and len(box) == 4 and all(-0.01 <= v <= 1.01 for v in box)


def test_manifests_match_the_documented_split_sizes_and_keep_reserved_photos_out():
    lists = [list(csv.reader((ANNOTATIONS / f).read_text(encoding="utf-8").splitlines()))[1:]
             for f in ("dataset_manifest.csv", "test_split_manifest.csv")]
    assert [Counter(r[0] for r in rows) for rows in lists] == [{"train": 3375, "valid": 446, "test": 666}, {"test": 705}]
    trained, evaluated = ({tuple(r) for r in rows} for rows in lists)
    assert {r for r in trained if r[0] == "test"} <= evaluated
    assert not {r[2] for r in trained if r[0] != "test"} & {r[2] for r in evaluated}
    reserved = {p["name"] for p in recorded("reserved_photos.json")}
    assert not reserved & {Path(r[1]).stem.partition("__")[2] for r in trained | evaluated}


def test_a_changed_or_missing_file_is_found_by_the_manifest(data):
    before = manifest.rows(data)
    assert len(before) == len(LABELS) and {r[0] for r in before} == set(SPLITS)
    (data / "train/labels/a.txt").write_text("")
    (data / "valid/images/b.jpg").unlink()
    result = manifest.compare(manifest.rows(data), before)
    assert result == {"recorded": 4, "identical": 2, "other image": 0, "other label": 1, "missing": 1, "additional": 0}
