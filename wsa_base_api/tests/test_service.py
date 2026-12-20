import base64
import io
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from wsa_base_api.backend import stat_dimension
from wsa_base_api.client import prepare_request
from wsa_base_api.server import build_app


TOKEN = "test-token-123456789012345678901234567890"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
CONTRACT = {
    "cameras": ["cam_high"], "frame_offsets": [-3, 0],
    "state_dim": 2, "action_dim": 2, "chunk_size": 2,
}


def encoded_frame(color, size=(6, 4), mode="RGB"):
    file = io.BytesIO()
    Image.new(mode, size, color).save(file, format="PNG")
    return base64.b64encode(file.getvalue()).decode("ascii")


def request_payload():
    return {
        "prompt": "Pick up the red block.",
        "state": [0.25, 0.5],
        "images": {"cam_high": [encoded_frame("red"), encoded_frame("blue")]},
    }


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.received = []

        def predict(observation):
            self.received.append(observation)
            return [[1.0, 2.0], [3.0, 4.0]]

        self.app = build_app(TOKEN, predict, CONTRACT)
        self.client = self.app.test_client()

    def test_health_and_auth(self):
        self.assertEqual(self.client.get("/healthz").get_json(), {"status": "ready"})
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            response = self.client.get("/v1/metadata", headers=headers)
            self.assertEqual(response.status_code, 401)
            self.assertIn("Bearer", response.headers["WWW-Authenticate"])
        response = self.client.post("/v1/infer", data="bad JSON")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.received, [])
        metadata = self.client.get("/v1/metadata", headers=HEADERS)
        self.assertEqual(metadata.get_json()["frame_offsets"], [-3, 0])
        self.assertEqual(metadata.get_json()["action_format"], "absolute")
        self.assertEqual(metadata.headers["Cache-Control"], "no-store")

    def test_inference_preserves_history_and_action_shape(self):
        response = self.client.post("/v1/infer", json=request_payload(), headers=HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"Action_Chunk": [[1.0, 2.0], [3.0, 4.0]]})
        observation, = self.received
        np.testing.assert_array_equal(observation["state"], np.array([0.25, 0.5], dtype=np.float32))
        history = observation["images"]["cam_high"]
        self.assertEqual(history.shape, (2, 4, 6, 3))
        self.assertEqual(history.dtype, np.uint8)
        np.testing.assert_array_equal(history[:, 0, 0], [[255, 0, 0], [0, 0, 255]])

    def test_validation_rejects_invalid_observations(self):
        red = encoded_frame("red")
        for changes in (
            {"prompt": " "}, {"state": [0]}, {"state": [True, 0]}, {"state": [float("nan"), 0]},
            {"images": {}}, {"images": {"cam_high": [red]}},
            {"images": {"cam_high": [red, "!invalid"]}},
            {"images": {"cam_high": [red, encoded_frame("red", (7, 7))]}},
            {"images": {"cam_high": [red, encoded_frame(1, mode="L")]}},
        ):
            with self.subTest(changes=tuple(changes)):
                response = self.client.post("/v1/infer", json=request_payload() | changes, headers=HEADERS)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json()["error"]["code"], "invalid_input")
        self.assertEqual(self.received, [])

    def test_transport_errors(self):
        self.assertEqual(self.client.post("/v1/infer", data="{}", headers=HEADERS).status_code, 415)
        response = self.client.post("/v1/infer", data="{", content_type="application/json", headers=HEADERS)
        self.assertEqual(response.get_json()["error"]["code"], "invalid_json")
        self.app.config["MAX_CONTENT_LENGTH"] = 16
        response = self.client.post("/v1/infer", json=request_payload(), headers=HEADERS)
        self.assertEqual(response.status_code, 413)

    def test_invalid_prediction_is_not_returned(self):
        app = build_app(TOKEN, lambda _: [[1, 2], [float("inf"), 0]], CONTRACT)
        with self.assertLogs(app.logger, "ERROR"):
            response = app.test_client().post("/v1/infer", json=request_payload(), headers=HEADERS)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json()["error"]["code"], "inference_failed")

    def test_single_inference_at_a_time(self):
        started = threading.Event()
        release = threading.Event()

        def slow_predict(_):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release the first inference.")
            return [[0, 0], [0, 0]]

        app = build_app(TOKEN, slow_predict, CONTRACT)
        payload = request_payload()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(app.test_client().post, "/v1/infer", json=payload, headers=HEADERS)
            try:
                self.assertTrue(started.wait(5))
                response = app.test_client().post("/v1/infer", json=payload, headers=HEADERS)
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.headers["Retry-After"], "1")
            finally:
                release.set()
            self.assertEqual(pending.result(5).status_code, 200)

    def test_client_reads_files_relative_to_observation(self):
        payload = request_payload()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name, frame in zip(("past.png", "current.png"), payload["images"]["cam_high"], strict=True):
                (path / name).write_bytes(base64.b64decode(frame))
            source = payload | {"images": {"cam_high": ["past.png", "current.png"]}}
            (path / "observation.json").write_text(json.dumps(source), encoding="utf-8")
            self.assertEqual(prepare_request(path / "observation.json"), payload)

    def test_stats_shape_must_match(self):
        stats = {"action": {name: [0, 1] for name in ("min", "max", "mean", "std")}}
        self.assertEqual(stat_dimension(stats, "action"), 2)
        stats["action"]["std"] = [1]
        with self.assertRaises(ValueError):
            stat_dimension(stats, "action")
