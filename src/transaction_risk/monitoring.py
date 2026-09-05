"""Label-free data-quality and drift checks against an earlier reference period.

The reference is the last days of the train window, when the rolling history windows have had time
to fill. Later periods are compared with it using the population stability index (PSI), with bins
taken from the reference alone. A shift shows that inputs or scores look different; it does not show
that a model has become less accurate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline
from .features.history import GRAPH_FEATURES, TABULAR_FEATURES

# Conventional rule-of-thumb levels, not statistical tests.
PSI_MODERATE = 0.1
PSI_LARGE = 0.25
# Calendar attributes differ between short periods by construction.
SKIPPED_FEATURES = ("hour", "day_of_week", "payment_type_code", "log_amount")


def population_stability(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI of a numeric variable. Missing values form their own bin."""
    reference = np.asarray(reference, dtype="float64")
    current = np.asarray(current, dtype="float64")
    known = reference[~np.isnan(reference)]
    edges = np.unique(np.quantile(known, np.linspace(0, 1, bins + 1)[1:-1])) if len(known) else []

    def shares(values: np.ndarray) -> np.ndarray:
        missing = np.isnan(values)
        counts = np.bincount(
            np.searchsorted(edges, values[~missing], side="right"), minlength=len(edges) + 1
        )
        counts = np.append(counts, missing.sum())
        return counts / max(len(values), 1)

    return _psi(shares(reference), shares(current))


def categorical_stability(reference: pd.Series, current: pd.Series) -> float:
    names = sorted(set(reference) | set(current))
    a = reference.value_counts(normalize=True).reindex(names, fill_value=0).to_numpy()
    b = current.value_counts(normalize=True).reindex(names, fill_value=0).to_numpy()
    return _psi(a, b)


def _psi(expected: np.ndarray, actual: np.ndarray, floor: float = 1e-4) -> float:
    expected, actual = np.maximum(expected, floor), np.maximum(actual, floor)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _level(value: float) -> str:
    return "large" if value >= PSI_LARGE else "moderate" if value >= PSI_MODERATE else "stable"


def _quality(events: pd.DataFrame, days: float) -> dict:
    content = [
        "source_account",
        "destination_account",
        "timestamp",
        "amount_minor",
        "currency",
        "payment_type",
    ]
    return {
        "events": int(len(events)),
        "events_per_day": round(len(events) / days, 1),
        "repeated_content_rows": int(events.duplicated(content).sum()),
        "self_transfers": int((events["source_account"] == events["destination_account"]).sum()),
        "share_source_without_history": float(events["src_is_new"].mean()),
        "share_destination_without_history": float(events["dst_is_new"].mean()),
    }


def monitor(run_dir: Path, reference_days: int = 14, window_days: int = 9) -> dict:
    """Compare consecutive periods after the train window with the reference period."""
    transactions, _, _ = pipeline.load_data(run_dir)  # labels are not used
    bounds = pipeline.load_bounds(run_dir)
    features = pd.read_csv(run_dir / "features.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    table = transactions.merge(features, on="transaction_id", validate="one_to_one")

    train_start, train_end = bounds["train"]
    day = pd.Timedelta(days=1)
    reference_start = max(train_start, train_end - reference_days * day)
    reference = table[(table["timestamp"] >= reference_start) & (table["timestamp"] < train_end)]
    if reference.empty:
        raise ValueError("the reference period holds no events")

    names = [n for n in (*TABULAR_FEATURES, *GRAPH_FEATURES) if n not in SKIPPED_FEATURES]
    # Scores have no train-window values, so their reference is the calibration window.
    calibration = predictions[predictions["split"] == "calibration"]
    score_reference = {
        model: group["calibrated_probability"].to_numpy()
        for model, group in calibration.groupby("model")
    }

    windows = []
    start = train_end
    end = bounds["test"][1]
    while start < end:
        stop = min(start + window_days * day, end)
        part = table[(table["timestamp"] >= start) & (table["timestamp"] < stop)]
        if not part.empty:
            drift = {
                name: population_stability(reference[name].to_numpy(), part[name].to_numpy())
                for name in names
            }
            drift["payment_type"] = categorical_stability(
                reference["payment_type"], part["payment_type"]
            )
            drift["currency"] = categorical_stability(reference["currency"], part["currency"])
            scores = predictions[predictions["transaction_id"].isin(part["transaction_id"])]
            windows.append(
                {
                    "from": start.isoformat(),
                    "to_exclusive": stop.isoformat(),
                    "quality": _quality(part, (stop - start) / day),
                    "drift": {
                        k: {"psi": round(v, 4), "level": _level(v)} for k, v in drift.items()
                    },
                    "score_drift": {
                        model: round(
                            population_stability(
                                score_reference[model], group["calibrated_probability"].to_numpy()
                            ),
                            4,
                        )
                        for model, group in scores.groupby("model")
                    },
                }
            )
        start = stop

    return {
        "dataset": pipeline.read_json(run_dir / "dataset.json")["id"],
        "reference": {
            "from": reference_start.isoformat(),
            "to_exclusive": train_end.isoformat(),
            "quality": _quality(reference, (train_end - reference_start) / day),
        },
        "score_reference": "calibration window",
        "levels": {"moderate": PSI_MODERATE, "large": PSI_LARGE},
        "windows": windows,
    }


def render(result: dict) -> str:
    lines = [
        "# Data quality and drift",
        "",
        "Generated by `transaction-risk monitor`. No labels are used. A shift is not evidence that "
        "accuracy has changed.",
        "",
        f"Dataset `{result['dataset']}`. Reference period: {result['reference']['from'][:10]} to "
        f"{result['reference']['to_exclusive'][:10]} (exclusive). Score distributions are compared "
        f"with the {result['score_reference']}.",
        "",
        "## Volume and quality",
        "",
        "| Period from | Events | Per day | Repeated rows | Self transfers | Source without "
        "history | Destination without history |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [("reference", result["reference"]["quality"])]
    rows += [(w["from"][:10], w["quality"]) for w in result["windows"]]
    for label, q in rows:
        lines.append(
            f"| {label} | {q['events']} | {q['events_per_day']} | {q['repeated_content_rows']} | "
            f"{q['self_transfers']} | {q['share_source_without_history']:.4f} | "
            f"{q['share_destination_without_history']:.4f} |"
        )
    lines += [
        "",
        f"## Inputs with PSI of at least {result['levels']['moderate']}",
        "",
        "| Period from | Input | PSI | Level |",
        "| --- | --- | ---: | --- |",
    ]
    found = False
    for window in result["windows"]:
        for name, entry in sorted(window["drift"].items(), key=lambda kv: -kv[1]["psi"]):
            if entry["level"] != "stable":
                found = True
                lines.append(
                    f"| {window['from'][:10]} | {name} | {entry['psi']:.3f} | {entry['level']} |"
                )
    if not found:
        lines.append("| | none | | |")
    lines += ["", "## Score distribution PSI", ""]
    lines += ["The first period is the score reference itself, so it reads zero.", ""]
    lines += ["| Period from | Model | PSI |", "| --- | --- | ---: |"]
    for window in result["windows"]:
        for model, value in window["score_drift"].items():
            lines.append(f"| {window['from'][:10]} | {model} | {value:.3f} |")
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, directory: Path) -> dict:
    result = monitor(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "monitoring.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (directory / "monitoring.md").write_text(render(result), encoding="utf-8", newline="\n")
    return result
