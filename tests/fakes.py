"""Stand-ins shared by the tests: a Workflow client with fixed output, and the real app on a free port."""
import base64
import socket
import threading
import time

import cv2
import numpy as np
import requests
import uvicorn

IMG = np.zeros((720, 1280, 3), np.uint8)


def jpeg_b64(color=(0, 0, 255)):
    img = np.zeros((72, 128, 3), np.uint8)
    img[:] = color
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


FULL_OUTPUT = {
    "annotated": {"type": "base64", "value": jpeg_b64()},
    "people": {"image": {"width": 1280, "height": 720}, "predictions": [
        {"x": 600, "y": 400, "width": 100, "height": 300, "confidence": 0.9, "class": "person", "tracker_id": 3}]},
    "people_in_zone": {"predictions": [
        {"x": 600, "y": 400, "width": 100, "height": 300, "confidence": 0.9, "class": "person", "tracker_id": 3}]},
    "zone_status": "ALERT",
    "barcode_boxes": {"predictions": [{"x": 10, "y": 10, "width": 50, "height": 20, "confidence": 0.8},
                                      {"x": 90, "y": 10, "width": 50, "height": 20, "confidence": 0.7}]},
    "barcode_reads": [{"predictions": [{"x": 11, "y": 10, "data": "4006381333931"}]}, {"predictions": []}],
    "hands": {"predictions": [{"x": 300, "y": 300, "width": 100, "height": 100, "confidence": 0.8, "class": "clean_hand"}]},
    "dirt_marks": {"predictions": [{"x": 310, "y": 310, "width": 10, "height": 10, "confidence": 0.6, "class": "dirt_mark"}]},
}


class FakeClient:
    def __init__(self, outputs=None, fail=False):
        self.outputs, self.fail, self.calls = outputs or FULL_OUTPUT, fail, []
        self.spec, self.spec_path = {"steps": [{"model_id": "fake-model"}]}, "workflows/fake.json"

    def run(self, frame, zone, confidence, fps):
        self.calls.append(frame.seq)
        if self.fail:
            raise ConnectionError("server down")
        return [self.outputs]

    def info(self):
        return None if self.fail else {"name": "Fake", "version": "0"}


class LiveServer:
    """Runs the real FastAPI app on an ephemeral port (no extra test dependencies)."""

    def __init__(self, app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(5)

    def get(self, path):
        return requests.get(f"http://127.0.0.1:{self.port}{path}", timeout=5)

    def post(self, path, json):
        return requests.post(f"http://127.0.0.1:{self.port}{path}", json=json, timeout=5)
