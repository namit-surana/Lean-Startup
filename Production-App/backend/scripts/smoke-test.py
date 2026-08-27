"""Run a minimal health check against a deployed API."""

from __future__ import annotations

import argparse
import json
from typing import Any
from urllib.request import Request, urlopen


def fetch_json(base_url: str, path: str, timeout: float) -> tuple[dict[str, Any], str]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        headers={"User-Agent": "document-rag-smoke-test/1.0"},
    )
    with urlopen(request, timeout=timeout) as response:  # noqa: S310
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        request_id = response.headers.get("x-request-id", "")
        payload = json.load(response)

    if not request_id:
        raise RuntimeError(f"{path} did not return an x-request-id header")
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path} did not return a JSON object")
    return payload, request_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Deployed URL, such as https://example.onrender.com")
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()

    live, live_request_id = fetch_json(args.base_url, "/health/live", args.timeout)
    ready, ready_request_id = fetch_json(args.base_url, "/health/ready", args.timeout)

    if live.get("status") != "alive":
        raise RuntimeError(f"Unexpected liveness response: {live}")
    if ready.get("status") != "ready":
        raise RuntimeError(f"Unexpected readiness response: {ready}")

    print(f"Liveness passed (request_id={live_request_id})")
    print(f"Readiness passed (request_id={ready_request_id})")


if __name__ == "__main__":
    main()
