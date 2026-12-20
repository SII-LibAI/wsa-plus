"""Standard-library command-line client for the WSA-Base API."""

import argparse
import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def call(url, token, endpoint, payload=None, timeout=120):
    target = urllib.parse.urlsplit(url)
    if (
        not target.hostname or target.username is not None or target.query or target.fragment
        or (target.scheme != "https" and not (
            target.scheme == "http" and target.hostname in {"localhost", "127.0.0.1", "::1"}
        ))
    ):
        raise ValueError("Use an HTTPS base URL, or HTTP on loopback for local testing.")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url.rstrip("/") + endpoint, data=data, headers=headers)
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        with exc:
            body = exc.read(8192).decode("utf-8", errors="replace")
            try:
                message = json.loads(body)["error"]["message"]
            except (ValueError, KeyError, TypeError):
                message = str(exc.reason)
            retry_after = exc.headers.get("Retry-After")
            retry_hint = f" Retry-After: {retry_after}." if retry_after else ""
        raise RuntimeError(f"HTTP {exc.code}. {message}{retry_hint}") from exc


def prepare_request(path):
    path = Path(path)
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or set(source) != {"prompt", "state", "images"}:
        raise ValueError("The request file must contain exactly prompt, state, and images.")
    cameras = source["images"]
    if not isinstance(cameras, dict) or not cameras or any(
        not isinstance(frames, list) or not frames
        or any(not isinstance(frame, str) or not frame for frame in frames)
        for frames in cameras.values()
    ):
        raise ValueError("Every camera must map to a list of local JPEG/PNG file paths.")
    source["images"] = {
        camera: [base64.b64encode((path.parent / file).read_bytes()).decode("ascii") for file in frames]
        for camera, frames in cameras.items()
    }
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("health")
    commands.add_parser("metadata")
    for command in ("prepare", "infer"):
        commands.add_parser(command).add_argument("request_file", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            result = prepare_request(args.request_file)
        else:
            url = os.environ.get("WSA_URL")
            token = os.environ.get("WSA_API_TOKEN")
            if not url or (args.command != "health" and not token):
                raise ValueError("Set WSA_URL and, for metadata or infer, WSA_API_TOKEN.")
            if args.command == "infer":
                result = call(url, token, "/v1/infer", prepare_request(args.request_file))
            elif args.command == "metadata":
                result = call(url, token, "/v1/metadata")
            else:
                result = call(url, None, "/healthz")
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
