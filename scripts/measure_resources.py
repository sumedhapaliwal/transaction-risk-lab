"""Measure feature-building and training cost on synthetic data of increasing size.

Each size runs in its own process so that peak memory belongs to that size alone.

    uv run python scripts/measure_resources.py

The "hub" case sends half of all events to one account, which is where per-event cost is highest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from transaction_risk.data.generator import GeneratorConfig, generate
from transaction_risk.features.history import build_features
from transaction_risk.models.baselines import train_model
from transaction_risk.resources import peak_memory_mb, timed


def measure(scale: float, hub: bool) -> dict:
    base = GeneratorConfig()
    fields = (
        "people",
        "merchants",
        "employers",
        "billers",
        "shopping_events",
        "peer_events",
        "group_collections",
        "family_splits",
        "settle_up_loops",
        "suspicious_episodes",
    )
    config = GeneratorConfig(**{f: int(getattr(base, f) * scale) for f in fields})
    stages: dict[str, float] = {}
    with timed(stages, "generate"):
        transactions, outcomes, _ = generate(config)
    if hub:
        transactions.loc[transactions.index % 2 == 0, "destination_account"] = "HUB"
    with timed(stages, "features"):
        features = build_features(transactions)
    with timed(stages, "fit_graph_model"):
        train_model("graph", features, outcomes["is_suspicious"], seed=7)
    return {
        "case": "hub" if hub else "standard",
        "events": len(transactions),
        "features_seconds": stages["features"],
        "events_per_second": round(len(transactions) / stages["features"]),
        "fit_seconds": stages["fit_graph_model"],
        "peak_memory_mb": peak_memory_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=float, nargs="+", default=[1, 2, 4])
    parser.add_argument("--one", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print(json.dumps(measure(float(args.one[0]), args.one[1] == "hub")))
        return
    cases = [(scale, "standard") for scale in args.scales] + [(1, "hub")]
    print("| Case | Events | Feature seconds | Events per second | Fit seconds | Peak MB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for scale, kind in cases:
        output = subprocess.run(
            [sys.executable, __file__, "--one", str(scale), kind],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        r = json.loads(output.strip().splitlines()[-1])
        print(
            f"| {r['case']} | {r['events']} | {r['features_seconds']} | {r['events_per_second']} "
            f"| {r['fit_seconds']} | {r['peak_memory_mb']} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
