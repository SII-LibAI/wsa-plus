"""Authenticated HTTP transport for a single WSA-Base policy."""

import base64
import binascii
import hmac
import io
import os
import re
import threading

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from werkzeug.exceptions import HTTPException


MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 2_097_152
MAX_PROMPT_CHARS = 2_048
MAX_FLOAT32 = float(np.finfo(np.float32).max)


def decode_frame(encoded, field):
    max_encoded_length = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
    if not isinstance(encoded, str) or not 0 < len(encoded) <= max_encoded_length:
        raise ValueError(f"{field} must contain a Base64 image of at most {MAX_IMAGE_BYTES} bytes.")
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{field} must use standard Base64 without a data URL prefix.") from exc
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(f"{field} exceeds {MAX_IMAGE_BYTES} decoded bytes.")
    try:
        with Image.open(io.BytesIO(content), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError(f"{field} exceeds {MAX_IMAGE_PIXELS} pixels.")
            if image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{field} must be a single RGB frame.")
            return np.array(image, dtype=np.uint8)
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{field} must be a decodable JPEG or PNG image.") from exc


def parse_observation(payload, contract):
    if not isinstance(payload, dict) or set(payload) != {"prompt", "state", "images"}:
        raise ValueError("The request must contain exactly prompt, state, and images.")
    prompt = payload["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt must be a non-empty string of at most {MAX_PROMPT_CHARS} characters.")
    state = payload["state"]
    state_dim = contract["state_dim"]
    if not isinstance(state, list) or len(state) != state_dim:
        raise ValueError(f"state must contain exactly {state_dim} finite numbers.")
    if any(type(value) not in (int, float) or not -MAX_FLOAT32 <= value <= MAX_FLOAT32 for value in state):
        raise ValueError(f"state must contain exactly {state_dim} finite float32-compatible numbers.")

    images = payload["images"]
    cameras = contract["cameras"]
    if not isinstance(images, dict) or set(images) != set(cameras):
        raise ValueError(f"images must contain exactly these cameras: {', '.join(cameras)}.")
    count = len(contract["frame_offsets"])
    decoded = {}
    for camera in cameras:
        encoded_frames = images[camera]
        if not isinstance(encoded_frames, list) or len(encoded_frames) != count:
            raise ValueError(f"images.{camera} must contain {count} frame(s) in frame_offsets order.")
        frames = [decode_frame(encoded, f"images.{camera}[{index}]") for index, encoded in enumerate(encoded_frames)]
        if any(frame.shape != frames[0].shape for frame in frames[1:]):
            raise ValueError(f"All frames for {camera} must have the same dimensions.")
        decoded[camera] = np.stack(frames, axis=0)
    return {"prompt": prompt, "state": np.asarray(state, dtype=np.float32), "images": decoded}


def error_response(status, code, message):
    return jsonify(error={"code": code, "message": message}), status


def build_app(token, predict, contract):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    inference_lock = threading.Lock()
    expected_token = token.encode("ascii")
    metadata = {
        **contract,
        "api_version": "v1",
        "model": "WSA-Base",
        "action_format": "absolute",
        "limits": {
            "body_bytes": MAX_BODY_BYTES,
            "image_bytes": MAX_IMAGE_BYTES,
            "image_pixels": MAX_IMAGE_PIXELS,
            "prompt_chars": MAX_PROMPT_CHARS,
        },
    }

    @app.after_request
    def prevent_caching(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.before_request
    def check_token():
        if request.path == "/healthz":
            return None
        scheme, _, supplied_token = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "bearer" and hmac.compare_digest(supplied_token.encode("utf-8"), expected_token):
            return None
        body, status = error_response(401, "unauthorized", "A valid Bearer token is required.")
        return body, status, {"WWW-Authenticate": 'Bearer realm="wsa-base"'}

    @app.errorhandler(HTTPException)
    def http_error(exc):
        details = {
            400: ("invalid_json", "The request body must contain valid JSON."),
            404: ("not_found", "Unknown API path."),
            405: ("method_not_allowed", "HTTP method is unsupported for this path."),
            413: ("payload_too_large", f"The request body exceeds {MAX_BODY_BYTES} bytes."),
            415: ("unsupported_media_type", "Use Content-Type: application/json."),
        }
        code, message = details.get(exc.code, ("http_error", exc.name))
        response = exc.get_response()
        response.set_data(app.json.dumps({"error": {"code": code, "message": message}}))
        response.mimetype = "application/json"
        return response

    @app.get("/healthz")
    def health():
        return jsonify(status="ready")

    @app.get("/v1/metadata")
    def describe():
        return jsonify(metadata)

    @app.post("/v1/infer")
    def infer():
        if not inference_lock.acquire(blocking=False):
            body, status = error_response(429, "busy", "The GPU is processing another request.")
            return body, status, {"Retry-After": "1"}
        try:
            try:
                payload = request.get_json()
            except RecursionError:
                return error_response(400, "invalid_json", "The JSON exceeds the supported nesting depth.")
            try:
                observation = parse_observation(payload, contract)
            except ValueError as exc:
                return error_response(400, "invalid_input", str(exc))

            try:
                chunk = np.asarray(predict(observation), dtype=np.float32)
                expected = (contract["chunk_size"], contract["action_dim"])
                if chunk.shape != expected or not np.isfinite(chunk).all():
                    raise RuntimeError(f"Invalid model output. Expected finite actions of shape {expected}, got {chunk.shape}.")
            except Exception:
                app.logger.exception("WSA-Base inference failed")
                return error_response(500, "inference_failed", "WSA-Base could not produce an action chunk.")
            return jsonify(Action_Chunk=chunk.tolist())
        finally:
            inference_lock.release()

    return app


def create_app():
    token = os.environ.get("WSA_API_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", token):
        raise ValueError("Set WSA_API_TOKEN to a URL-safe token of at least 32 characters.")
    settings_path = os.environ.get("WSA_API_SETTINGS")
    if not settings_path:
        raise ValueError("Set WSA_API_SETTINGS to the deployment settings JSON path.")

    from .backend import load_backend

    predict, contract = load_backend(settings_path)
    return build_app(token, predict, contract)
