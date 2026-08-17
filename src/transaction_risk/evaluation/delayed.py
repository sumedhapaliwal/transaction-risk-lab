"""Delayed-label and ablation experiments from a predeclared matrix (configs/experiments.toml).

For each generator seed the events and features are built once. Each label delay then changes only
``label_available_at``. No model is fitted on a label before that time; the evaluator uses all
test labels afterwards.

Boosted trees are run under three schedules:

* train_window: fitted on the train window with labels available when it ends (the protocol of the
  main evaluation, and the one the temporal model uses);
* fixed_at_test_start: fitted once on every label available when the test period starts;
* periodic_refit: refitted every few days on every label available at that moment.

The last two start from the same information and differ only in whether newer labels are used.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..data.generator import GeneratorConfig, generate
from ..features.history import build_features
from ..models.baselines import train_model
from . import metrics
from .splits import Bounds, assign_split, usable_labels

SCHEDULES = ("train_window", "fixed_at_test_start", "periodic_refit")
ABLATIONS = {"no_memory": {"use_memory": False}, "no_time_encoding": {"use_time": False}}


@dataclass(frozen=True)
class MatrixConfig:
    seeds: tuple[int, ...] = (7, 11, 13)
    label_delays_days: tuple[float, ...] = (0, 1, 3, 7)
    refit_every_days: int = 3
    ablation_delay_days: float = 3
    review_per_day: int = 10
    temporal: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def load(path: Path) -> MatrixConfig:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))["matrix"]
        for key in ("seeds", "label_delays_days"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return MatrixConfig(**raw)


def new_account_mask(transactions: pd.DataFrame, known_before: pd.Timestamp) -> np.ndarray:
    """Events with at least one account that had no activity before ``known_before``."""
    earlier = transactions[transactions["timestamp"] < known_before]
    known = set(earlier["source_account"]) | set(earlier["destination_account"])
    return (
        ~transactions["source_account"].isin(known)
        | ~transactions["destination_account"].isin(known)
    ).to_numpy()


def _measure(table: pd.DataFrame, scores: np.ndarray, new: np.ndarray, k: int) -> dict:
    """Test-period figures. ``scores`` is aligned with ``table``."""
    test = (table["split"] == "test").to_numpy()
    part = pd.DataFrame(
        {
            "transaction_id": table["transaction_id"].to_numpy()[test],
            "period": table["as_of"].dt.floor("D").astype(str).to_numpy()[test],
            "label": table["is_suspicious"].to_numpy()[test],
            "score": scores[test],
            "new": new[test],
        }
    )
    if part["score"].isna().any():
        raise ValueError("some test events were not scored")
    top = metrics.top_k_per_period(part, k)
    result = {
        "average_precision": metrics.average_precision(part["label"], part["score"]),
        "precision_top_k": top["precision"],
        "recall_top_k": top["recall"],
    }
    for title, mask in (("seen_accounts", ~part["new"]), ("new_accounts", part["new"])):
        sub = part[mask]
        result[title] = {
            "events": int(len(sub)),
            "positives": int(sub["label"].sum()),
            "average_precision": metrics.average_precision(sub["label"], sub["score"]),
        }
    return result


def _boosted(
    name: str, table: pd.DataFrame, bounds: Bounds, schedule: str, matrix: MatrixConfig, seed: int
) -> tuple[np.ndarray, dict]:
    """Scores for the test period under one update schedule."""
    scores = np.full(len(table), np.nan)
    start, end = bounds["test"]
    after_warmup = table["as_of"] >= bounds["train"][0]

    def fit(mask: pd.Series):
        rows = table[mask]
        return train_model(name, rows, rows["is_suspicious"], seed), rows

    def available(moment: pd.Timestamp) -> pd.Series:
        return after_warmup & (table["as_of"] < moment) & (table["label_available_at"] <= moment)

    if schedule == "train_window":
        model, rows = fit(usable_labels(table, bounds)["train"])
    elif schedule == "fixed_at_test_start":
        model, rows = fit(available(start))
    else:
        fits = 0
        moment = start
        while moment < end:
            following = moment + pd.Timedelta(days=matrix.refit_every_days)
            window = (table["as_of"] >= moment) & (table["as_of"] < following)
            model, rows = fit(available(moment))
            if window.any():
                scores[window.to_numpy()] = model.raw_scores(table[window])
            fits += 1
            moment = following
        return scores, {
            "fits": fits,
            "labelled_rows_last_fit": int(len(rows)),
            "positives_last_fit": int(rows["is_suspicious"].sum()),
        }
    test = table["split"] == "test"
    scores[test.to_numpy()] = model.raw_scores(table[test])
    return scores, {
        "fits": 1,
        "labelled_rows_last_fit": int(len(rows)),
        "positives_last_fit": int(rows["is_suspicious"].sum()),
    }


def _temporal(
    transactions: pd.DataFrame, table: pd.DataFrame, bounds: Bounds, seed: int, settings: dict
) -> tuple[np.ndarray, dict]:
    from ..models import temporal

    masks = usable_labels(table, bounds)
    config = temporal.TemporalConfig(seed=seed, **settings)
    model, history = temporal.train_temporal_model(
        transactions,
        table["is_suspicious"].to_numpy(),
        masks["train"].to_numpy(),
        masks["calibration"].to_numpy(),
        config,
    )
    scores = model.score(model.stream(transactions))
    best = max(history, key=lambda h: h["validation_average_precision"] or -1.0)
    return scores, {
        "labelled_rows_last_fit": int(masks["train"].sum()),
        "positives_last_fit": int(table.loc[masks["train"], "is_suspicious"].sum()),
        "chosen_epoch": best["epoch"],
        "validation_average_precision": best["validation_average_precision"],
        "fit_seconds": round(sum(h["seconds"] for h in history), 1),
    }


def run_seed(
    seed: int,
    matrix: MatrixConfig,
    generator: dict | None = None,
    split=None,
    temporal_settings: dict | None = None,
    log=print,
) -> dict:
    """Every cell of the matrix for one generator seed. Overrides exist for short test runs."""
    config = ExperimentConfig()
    split = config.split if split is None else split
    source = GeneratorConfig(**({"seed": seed} | (generator or {})))
    transactions, outcomes, _ = generate(source)
    features = build_features(transactions)
    bounds = split.boundaries(pd.Timestamp(source.start, tz="UTC"))
    new = new_account_mask(transactions, bounds["train"][1])
    end = bounds["test"][1]

    runs: list[dict] = []
    censoring: list[dict] = []
    for delay in matrix.label_delays_days:
        table = features.merge(outcomes, on="transaction_id", validate="one_to_one")
        table["label_available_at"] = table["as_of"] + pd.Timedelta(days=delay)
        table["split"] = assign_split(table["as_of"], bounds)
        masks = usable_labels(table, bounds)
        unmatured = (table["split"] == "test") & (table["label_available_at"] > end)
        censoring.append(
            {
                "delay_days": delay,
                "train_rows_not_yet_labelled_at_fit": int(
                    ((table["split"] == "train") & ~masks["train"]).sum()
                ),
                "test_rows_unlabelled_at_end_of_data": int(unmatured.sum()),
                "of_which_positive": int(table.loc[unmatured, "is_suspicious"].sum()),
            }
        )

        def record(model: str, schedule: str, scores, info, delay=delay, table=table) -> None:
            cell = {"model": model, "schedule": schedule, "delay_days": delay}
            cell |= _measure(table, scores, new, matrix.review_per_day) | info
            runs.append(cell)
            log(f"seed {seed} delay {delay}: {model} {schedule} AP {cell['average_precision']:.3f}")

        for name in ("tabular", "graph"):
            for schedule in SCHEDULES:
                scores, info = _boosted(name, table, bounds, schedule, matrix, seed)
                record(name, schedule, scores, info)
        if matrix.temporal:
            variants = {"temporal": {}}
            if delay == matrix.ablation_delay_days:
                variants |= {f"temporal_{k}": v for k, v in ABLATIONS.items()}
            for name, switches in variants.items():
                scores, info = _temporal(
                    transactions,
                    table,
                    bounds,
                    seed,
                    (temporal_settings or {}) | switches,
                )
                record(name, "train_window", scores, info)

    return {
        "seed": seed,
        "dataset_id": source.dataset_id,
        "events": int(len(transactions)),
        "positives": int(outcomes["is_suspicious"].sum()),
        "censoring": censoring,
        "runs": runs,
    }


def summarise(results: list[dict]) -> list[dict]:
    """Mean and range over seeds for every cell. The range is seed spread, not an interval."""
    cells: dict[tuple, list[dict]] = {}
    for result in results:
        for run in result["runs"]:
            cells.setdefault((run["model"], run["schedule"], run["delay_days"]), []).append(run)
    summary = []
    for (model, schedule, delay), runs in cells.items():
        entry = {"model": model, "schedule": schedule, "delay_days": delay, "seeds": len(runs)}
        for key in ("average_precision", "recall_top_k"):
            values = [r[key] for r in runs]
            entry[key] = {
                "mean": float(np.mean(values)),
                "min": float(min(values)),
                "max": float(max(values)),
            }
        for group in ("seen_accounts", "new_accounts"):
            values = [r[group]["average_precision"] for r in runs]
            values = [v for v in values if v is not None]
            entry[group] = {
                "positives": int(sum(r[group]["positives"] for r in runs)),
                "events": int(sum(r[group]["events"] for r in runs)),
                "mean_average_precision": float(np.mean(values)) if values else None,
            }
        summary.append(entry)
    return summary


def render(payload: dict) -> str:
    matrix = payload["matrix"]
    spread = lambda v: f"{v['mean']:.3f} ({v['min']:.3f} to {v['max']:.3f})"  # noqa: E731
    lines = [
        "# Delayed labels and ablations",
        "",
        "Generated by `transaction-risk experiments` on the project's synthetic data. The matrix "
        "was fixed in `configs/experiments.toml` before it was run.",
        "",
        f"Seeds {', '.join(str(s) for s in matrix['seeds'])}. Figures are means over seeds with "
        "the lowest and highest seed in brackets. That spread describes variation between "
        "generated datasets; it is not a sampling confidence interval, and three seeds are few.",
        "",
        "## Held-out average precision",
        "",
        "| Model | Schedule | Delay (days) | Average precision | "
        f"Recall, top {matrix['review_per_day']} per day |",
        "| --- | --- | ---: | --- | --- |",
    ]
    for row in payload["summary"]:
        lines.append(
            f"| {row['model']} | {row['schedule']} | {row['delay_days']} | "
            f"{spread(row['average_precision'])} | {spread(row['recall_top_k'])} |"
        )
    lines += [
        "",
        "## Seen and new accounts",
        "",
        "An event counts as new when either account had no activity before the train window "
        "ended. Counts are summed over seeds.",
        "",
        "| Model | Schedule | Delay (days) | Seen: positives | Seen: AP | New: positives | "
        "New: AP |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    number = lambda v: "undefined" if v is None else f"{v:.3f}"  # noqa: E731
    for row in payload["summary"]:
        lines.append(
            f"| {row['model']} | {row['schedule']} | {row['delay_days']} | "
            f"{row['seen_accounts']['positives']} | "
            f"{number(row['seen_accounts']['mean_average_precision'])} | "
            f"{row['new_accounts']['positives']} | "
            f"{number(row['new_accounts']['mean_average_precision'])} |"
        )
    lines += [
        "",
        "## Labels not available in time",
        "",
        "| Seed | Delay (days) | Train rows unlabelled at fit | Test rows unlabelled at end of "
        "data | Of which suspicious |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in payload["seeds"]:
        for row in result["censoring"]:
            lines.append(
                f"| {result['seed']} | {row['delay_days']} | "
                f"{row['train_rows_not_yet_labelled_at_fit']} | "
                f"{row['test_rows_unlabelled_at_end_of_data']} | {row['of_which_positive']} |"
            )
    lines += [
        "",
        "Test figures use every test label retrospectively, including those that would not yet "
        "have arrived when the data ends.",
    ]
    return "\n".join(lines) + "\n"


def write_report(results: list[dict], matrix: MatrixConfig, extra: dict, directory: Path) -> dict:
    payload = {
        "matrix": matrix.to_dict(),
        **extra,
        "summary": summarise(results),
        "seeds": results,
    }
    payload["matrix"]["seeds"] = [r["seed"] for r in results]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (directory / "report.md").write_text(render(payload), encoding="utf-8", newline="\n")
    return payload
