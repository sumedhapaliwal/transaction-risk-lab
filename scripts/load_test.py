"""Measure the local service under a small concurrent load.

Starts its own server on a temporary copy of a prepared run, so nothing in the run changes, and
stops it afterwards.

    uv run python scripts/load_test.py --run-dir artifacts/demo
"""

from __future__ import annotations

import argparse
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

REQUESTS = 200
CONCURRENCY = (1, 4, 16)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def measure(send, concurrency: int, requests: int) -> dict:
    def one(number: int) -> float:
        started = time.perf_counter()
        response = send(number)
        response.raise_for_status()
        return (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        times = list(pool.map(one, range(requests)))
    elapsed = time.perf_counter() - started
    return {
        "p50": float(np.percentile(times, 50)),
        "p95": float(np.percentile(times, 95)),
        "rate": requests / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--out", type=Path, help="also write the table to this Markdown file")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        copy = Path(temporary) / "run"
        shutil.copytree(args.run_dir, copy, ignore=shutil.ignore_patterns("service.sqlite"))
        port = free_port()
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "transaction_risk.cli",
                "serve",
                "--run-dir",
                str(copy),
                "--port",
                str(port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
                for _ in range(240):
                    try:
                        client.get("/health").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(0.25)
                else:
                    raise RuntimeError("the server did not start")
                lines = run(client)
        finally:
            server.terminate()
            server.wait(timeout=30)

    header = [
        "# Service load test",
        "",
        f"{REQUESTS} requests per row against one local server process on {platform.system()} "
        f"{platform.release()} ({platform.machine()}), client on the same machine, "
        f"{datetime.now(UTC):%Y-%m-%d} UTC. One run; indicative only, not a capacity claim.",
        "",
        "| Request | Concurrent clients | p50 ms | p95 ms | Requests per second |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    text = "\n".join(header + lines) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")


def run(client: httpx.Client) -> list[str]:
    clock = datetime.fromisoformat(client.get("/session").json()["clock"])
    sequence = iter(range(1, 10**9))

    def score(_: int) -> httpx.Response:
        # Every event shares one later timestamp, so concurrent order cannot make one stale.
        number = next(sequence)
        event = {
            "transaction_id": f"LOAD{number}",
            "source_account": f"LOAD-a{number % 20}",
            "destination_account": f"LOAD-b{number % 7}",
            "timestamp": (clock + timedelta(hours=1)).isoformat(),
            "amount_minor": 1000 + number,
            "currency": "USD",
            "payment_type": "instant",
        }
        return client.post("/score", json={"events": [event]})

    requests = {
        "GET /health": lambda _: client.get("/health"),
        "GET /alerts (50)": lambda _: client.get("/alerts"),
        "POST /score (one event)": score,
    }
    lines = []
    for name, send in requests.items():
        for concurrency in CONCURRENCY:
            result = measure(send, concurrency, REQUESTS)
            lines.append(
                f"| {name} | {concurrency} | {result['p50']:.1f} | {result['p95']:.1f} | "
                f"{result['rate']:.0f} |"
            )
    return lines


if __name__ == "__main__":
    main()
