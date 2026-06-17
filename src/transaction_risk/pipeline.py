"""Generate, train and evaluate a run, persisting every step under one run directory."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data.contracts import validate_outcomes, validate_transactions
from .data.generator import SUSPICIOUS_PATTERNS, generate
from .evaluation import metrics
from .evaluation.splits import assign_split, usable_labels
from .features.history import FEATURE_SCHEMA_VERSION, HistoryState, build_features, iter_batches
from .models.baselines import HYPERPARAMETERS, MODEL_FEATURES, RiskModel, train_model

DATA_FILES = ("transactions.csv", "outcomes.csv", "truth.csv")
TRAINED_FILES = (
    "features.csv",
    "predictions.csv",
    "selection.json",
    *(f"model_{name}.joblib" for name in MODEL_FEATURES),
)


EVALUATION_FILES = ("metrics.json", "manifest.json", "report.md")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def _discard(run_dir: Path, names: tuple[str, ...]) -> None:
    """Remove outputs that no longer correspond to what is about to be written."""
    for name in names:
        (run_dir / name).unlink(missing_ok=True)


def generate_data(config: ExperimentConfig, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    _discard(run_dir, (*TRAINED_FILES, *EVALUATION_FILES))
    for name, frame in zip(DATA_FILES, generate(config.generator), strict=True):
        _write_csv(frame, run_dir / name)
    _write_json(run_dir / "config.json", config.to_dict())


def load_data(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [n for n in DATA_FILES if not (run_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"no data in {run_dir} (missing {missing}); run `generate` first")
    transactions = validate_transactions(pd.read_csv(run_dir / "transactions.csv"))
    outcomes = validate_outcomes(pd.read_csv(run_dir / "outcomes.csv"))
    truth = pd.read_csv(run_dir / "truth.csv", keep_default_na=False)
    return transactions, outcomes, truth


def data_start(config: ExperimentConfig) -> pd.Timestamp:
    return pd.Timestamp(config.generator.start, tz="UTC")


def modelling_table(
    features: pd.DataFrame, outcomes: pd.DataFrame, config: ExperimentConfig
) -> pd.DataFrame:
    table = features.merge(outcomes, on="transaction_id", how="left", validate="one_to_one")
    table["split"] = assign_split(table["as_of"], config.split, data_start(config))
    return table


def fit_models(table: pd.DataFrame, config: ExperimentConfig) -> tuple[dict[str, RiskModel], dict]:
    """Fit, calibrate and choose operating points without touching test labels."""
    start = data_start(config)
    masks = usable_labels(table, config.split, start)
    bounds = config.split.boundaries(start)
    threshold_window = table[table["split"] == "threshold"]
    window_days = (bounds["threshold"][1] - bounds["threshold"][0]) / pd.Timedelta(days=1)

    models: dict[str, RiskModel] = {}
    selection: dict = {
        "rows_used": {
            step: {
                "rows": int(mask.sum()),
                "positives": int(table.loc[mask, "is_suspicious"].sum()),
                "excluded_label_not_yet_available": int(((table["split"] == step) & ~mask).sum()),
            }
            for step, mask in masks.items()
        },
        "operating_points": {},
    }
    for name in MODEL_FEATURES:
        fit_rows = table[masks["train"]]
        model = train_model(name, fit_rows, fit_rows["is_suspicious"], config.generator.seed)
        calibration = table[masks["calibration"]]
        model.calibrate(calibration, calibration["is_suspicious"])
        if model.calibrator is None:
            raise ValueError("calibration window needs both classes")
        labelled = table[masks["threshold"]]
        probabilities = model.calibrated(model.raw_scores(labelled))
        points = {
            "f1": metrics.best_f1_threshold(labelled["is_suspicious"], probabilities),
            "capacity": metrics.capacity_threshold(
                model.calibrated(model.raw_scores(threshold_window)),
                window_days,
                config.evaluation.alerts_per_day,
            ),
        }
        models[name] = model
        selection["operating_points"][name] = points
    return models, selection


def predict(models: dict[str, RiskModel], table: pd.DataFrame) -> pd.DataFrame:
    """Predictions for every event after the training window."""
    scored = table[table["split"].isin(["calibration", "threshold", "test"])]
    frames = []
    for name, model in models.items():
        started = time.perf_counter()
        raw = model.raw_scores(scored)
        probability = model.calibrated(raw)
        per_row_ms = (time.perf_counter() - started) * 1000 / len(scored)
        frames.append(
            pd.DataFrame(
                {
                    "transaction_id": scored["transaction_id"].to_numpy(),
                    "model": name,
                    "split": scored["split"].to_numpy(),
                    "raw_score": raw,
                    "calibrated_probability": probability,
                    "model_version": model.version,
                    "scoring_ms": per_row_ms,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def train(run_dir: Path) -> None:
    config = load_config(run_dir)
    _discard(run_dir, EVALUATION_FILES)
    transactions, outcomes, _ = load_data(run_dir)
    features = build_features(transactions)
    table = modelling_table(features, outcomes, config)
    models, selection = fit_models(table, config)
    for name, model in models.items():
        model.save(run_dir / f"model_{name}.joblib")
    _write_csv(features, run_dir / "features.csv")
    _write_csv(predict(models, table), run_dir / "predictions.csv")
    _write_json(run_dir / "selection.json", selection)


def load_config(run_dir: Path) -> ExperimentConfig:
    from .config import EvaluationConfig
    from .data.generator import GeneratorConfig
    from .evaluation.splits import SplitConfig

    raw = read_json(run_dir / "config.json")
    raw["evaluation"]["top_k"] = tuple(raw["evaluation"]["top_k"])
    return ExperimentConfig(
        generator=GeneratorConfig(**raw["generator"]),
        split=SplitConfig(**raw["split"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
    )


def load_models(run_dir: Path) -> dict[str, RiskModel]:
    return {name: RiskModel.load(run_dir / f"model_{name}.joblib") for name in MODEL_FEATURES}


def measure_latency(transactions: pd.DataFrame, models: dict[str, RiskModel], events: int) -> dict:
    """Single-event replay latency: feature computation plus one model call."""
    warmup = 50
    batches = list(iter_batches(transactions))
    measured = sum(len(b) for b in batches)
    skip = max(0, measured - events - warmup)
    state = HistoryState()
    samples: dict[str, list[float]] = {name: [] for name in models}
    seen = 0
    for batch in batches:
        if seen < skip:
            state.score_batch(batch)
            seen += len(batch)
            continue
        rows, feature_ms = [], []
        for tx in batch:
            started = time.perf_counter()
            rows.append(state.features(tx))
            feature_ms.append((time.perf_counter() - started) * 1000)
        for tx, row, spent in zip(batch, rows, feature_ms, strict=True):
            frame = pd.DataFrame([row])
            for name, model in models.items():
                started = time.perf_counter()
                model.calibrated(model.raw_scores(frame))
                if seen >= skip + warmup:
                    samples[name].append(spent + (time.perf_counter() - started) * 1000)
            state.update(tx)
            seen += 1
    result = {
        "scope": "computing the full feature set (tabular and graph, for either model) plus "
        "one calibrated model call, in process",
        "batch_size": 1,
        "warmup_events": warmup,
    }
    for name, values in samples.items():
        result[name] = {
            "events": len(values),
            "p50_ms": round(float(np.percentile(values, 50)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3),
            "events_per_second": round(1000 / float(np.mean(values)), 1),
        }
    return result


def _split_summary(table: pd.DataFrame, config: ExperimentConfig) -> list[dict]:
    rows = []
    for name, (lo, hi) in config.split.boundaries(data_start(config)).items():
        part = table[table["split"] == name]
        rows.append(
            {
                "split": name,
                "from": lo.date().isoformat(),
                "to_exclusive": hi.date().isoformat(),
                "events": int(len(part)),
                "positives": int(part["is_suspicious"].sum()),
                "prevalence": float(part["is_suspicious"].mean()) if len(part) else None,
            }
        )
    return rows


def _score_model(part: pd.DataFrame, points: dict, config: ExperimentConfig) -> dict:
    labels, probability = part["label"], part["score"]
    result = {
        "average_precision": metrics.average_precision(labels, probability),
        "brier": metrics.brier(labels, probability),
        "operating_points": {
            key: metrics.at_threshold(labels, probability, value) for key, value in points.items()
        },
        "daily_top_k": [metrics.daily_top_k(part, k) for k in config.evaluation.top_k],
        "calibration": metrics.calibration_bins(labels, probability),
        "pr_curve": metrics.pr_points(labels, probability),
    }
    cut = points["f1"]
    slices = []
    for title, mask in (
        ("source account has no history", part["src_is_new"] == 1),
        ("source account has history", part["src_is_new"] == 0),
    ):
        sub = part[mask]
        slices.append(
            {
                "slice": title,
                "events": int(len(sub)),
                "positives": int(sub["label"].sum()),
                "average_precision": metrics.average_precision(sub["label"], sub["score"]),
                "recall_at_f1_threshold": metrics.at_threshold(sub["label"], sub["score"], cut)[
                    "recall"
                ],
            }
        )
    result["account_slices"] = slices
    patterns = []
    for pattern in SUSPICIOUS_PATTERNS:
        sub = part[(part["pattern"] == pattern) & (part["label"] == 1)]
        hit = sub[sub["score"] >= cut]
        patterns.append(
            {
                "pattern": pattern,
                "positives": int(len(sub)),
                "recall_at_f1_threshold": len(hit) / len(sub) if len(sub) else None,
                "episodes": int(sub["episode_id"].nunique()),
                "episodes_with_an_alert": int(hit["episode_id"].nunique()),
            }
        )
    result["pattern_slices"] = patterns
    benign = part[
        (part["label"] == 0)
        & part["pattern"].isin(
            ["group_collection", "family_split", "settle_up", "settlement", "payroll"]
        )
    ]
    result["false_alerts_by_benign_pattern"] = {
        str(pattern): {
            "events": int(len(group)),
            "false_alerts": int((group["score"] >= cut).sum()),
        }
        for pattern, group in benign.groupby("pattern")
    }
    return result


def scored_test_rows(run_dir: Path, model: str) -> pd.DataFrame:
    """Saved test predictions joined to evaluator-only labels for one model."""
    _, outcomes, truth = load_data(run_dir)
    features = pd.read_csv(
        run_dir / "features.csv", usecols=["transaction_id", "as_of", "src_is_new"]
    )
    predictions = pd.read_csv(run_dir / "predictions.csv")
    part = predictions[(predictions["model"] == model) & (predictions["split"] == "test")]
    part = (
        part.merge(features, on="transaction_id", validate="one_to_one")
        .merge(outcomes, on="transaction_id", validate="one_to_one")
        .merge(truth, on="transaction_id", validate="one_to_one")
    )
    part["day"] = pd.to_datetime(part["as_of"], utc=True).dt.date.astype(str)
    part["score"] = part["calibrated_probability"]
    part["label"] = part["is_suspicious"]
    return part.reset_index(drop=True)


def _code_revision() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src", "configs"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{revision}{'+uncommitted' if dirty else ''}"


def evaluate(run_dir: Path) -> dict:
    """Compute metrics from the saved predictions and write metrics.json and manifest.json."""
    config = load_config(run_dir)
    transactions, outcomes, _ = load_data(run_dir)
    features = pd.read_csv(run_dir / "features.csv")
    features["as_of"] = pd.to_datetime(features["as_of"], utc=True)
    table = modelling_table(features, outcomes, config)
    selection = read_json(run_dir / "selection.json")
    models = load_models(run_dir)

    result: dict = {
        "dataset": {
            "id": config.generator.dataset_id,
            "kind": "synthetic",
            "seed": config.generator.seed,
            "events": int(len(transactions)),
            "positives": int(outcomes["is_suspicious"].sum()),
            "accounts": int(
                pd.concat(
                    [transactions["source_account"], transactions["destination_account"]]
                ).nunique()
            ),
        },
        "splits": _split_summary(table, config),
        "selection": selection,
        "average_precision_definition": "sklearn average_precision_score (step-wise, "
        "not trapezoidal)",
        "models": {},
    }
    joined = None
    for name, model in models.items():
        part = scored_test_rows(run_dir, name)
        result["models"][name] = {
            "model_version": model.version,
            "features": len(model.feature_names),
            "test": _score_model(part, selection["operating_points"][name], config),
        }
        column = part[["transaction_id", "day", "label", "score"]].rename(columns={"score": name})
        joined = (
            column
            if joined is None
            else joined.merge(column, on=["transaction_id", "day", "label"], validate="one_to_one")
        )
    result["confidence"] = metrics.day_bootstrap(
        joined, list(models), config.evaluation.bootstrap_resamples, config.generator.seed
    )
    result["latency"] = measure_latency(transactions, models, config.evaluation.latency_events)
    _write_json(run_dir / "metrics.json", result)

    outputs = sorted({*DATA_FILES, *TRAINED_FILES, "config.json", "metrics.json", "manifest.json"})
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": _code_revision(),
        "source_sha256": _checksum(run_dir),
        "seed": config.generator.seed,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "model_hyperparameters": HYPERPARAMETERS,
        "split_boundaries": {
            k: [lo.isoformat(), hi.isoformat()]
            for k, (lo, hi) in config.split.boundaries(data_start(config)).items()
        },
        "config": config.to_dict(),
        "dependencies": {
            "python": platform.python_version(),
            **{
                p: version(p)
                for p in ("numpy", "pandas", "scikit-learn", "networkx", "plotly", "streamlit")
            },
        },
        "hardware": {
            "system": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "outputs": outputs,
    }
    _write_json(run_dir / "manifest.json", manifest)
    return result


def is_complete(run_dir: Path) -> bool:
    """All artefacts exist and were evaluated against the data now in the directory."""
    names = (*DATA_FILES, *TRAINED_FILES, "config.json", "metrics.json", "manifest.json")
    if not all((run_dir / n).exists() for n in names):
        return False
    return read_json(run_dir / "manifest.json")["source_sha256"] == _checksum(run_dir)


def _checksum(run_dir: Path) -> str:
    return hashlib.sha256((run_dir / "transactions.csv").read_bytes()).hexdigest()
