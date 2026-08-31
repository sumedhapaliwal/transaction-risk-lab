"""Prepare data, train and evaluate a run, persisting every step under one run directory."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data.contracts import validate_outcomes, validate_transactions
from .data.generator import SUSPICIOUS_PATTERNS, generate
from .data.ibm import read_ibm
from .evaluation import metrics
from .evaluation.splits import (
    Bounds,
    assign_split,
    bounds_from_json,
    bounds_to_json,
    usable_labels,
)
from .features.history import FEATURE_SCHEMA_VERSION, HistoryState, build_features, iter_batches
from .models.baselines import CANDIDATES, MODEL_NAMES, RiskModel, platt_fit, train_model
from .models.rules import RULES, RuleModel
from .resources import peak_memory_mb, timed

DATA_FILES = ("transactions.csv", "outcomes.csv", "truth.csv")
# Written together with the data.
DATA_RECORDS = ("config.json", "dataset.json", "splits.json")
IMPORT_FILES = ("import_report.json", "rejected.csv")
TRAINED_FILES = (
    "features.csv",
    "predictions.csv",
    "selection.json",
    "resources.json",
    *(f"model_{name}.joblib" for name in MODEL_NAMES),
)
EVALUATION_FILES = ("metrics.json", "manifest.json", "report.md")
# Optional neural models, added to a trained run by `train_gnn` and `train_temporal`.
NEURAL_MODELS = ("gnn", "temporal")
NEURAL_FILES = (
    "model_gnn.pt",
    "gnn_history.json",
    "model_temporal.pt",
    "temporal_history.json",
)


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


def data_start(config: ExperimentConfig) -> pd.Timestamp:
    return pd.Timestamp(config.generator.start, tz="UTC")


def split_bounds(config: ExperimentConfig, transactions: pd.DataFrame) -> Bounds:
    """Resolve the configured split to fixed timestamps."""
    if config.fractions is not None:
        return config.fractions.boundaries(transactions["timestamp"])
    return config.split.boundaries(data_start(config))


def _save_data(config: ExperimentConfig, run_dir: Path, tables: tuple, dataset: dict) -> None:
    bounds = split_bounds(config, tables[0])  # fails before anything on disk is touched
    run_dir.mkdir(parents=True, exist_ok=True)
    _discard(
        run_dir,
        (*TRAINED_FILES, *NEURAL_FILES, *EVALUATION_FILES, *IMPORT_FILES, *DATA_RECORDS),
    )
    for name, frame in zip(DATA_FILES, tables, strict=True):
        _write_csv(frame, run_dir / name)
    _write_json(run_dir / "config.json", config.to_dict())
    _write_json(run_dir / "dataset.json", dataset)
    _write_json(run_dir / "splits.json", bounds_to_json(bounds))


def generate_data(config: ExperimentConfig, run_dir: Path) -> None:
    if config.ingest is not None:
        raise ValueError("this configuration describes imported data; use `import-ibm`")
    dataset = {
        "id": config.generator.dataset_id,
        "kind": "synthetic",
        "seed": config.seed,
    }
    _save_data(config, run_dir, generate(config.generator), dataset)


def import_ibm(config: ExperimentConfig, source: Path, run_dir: Path) -> dict:
    """Import a local IBM AML CSV into ``run_dir``. Returns the import report."""
    if config.ingest is None:
        raise ValueError("importing needs a configuration with [ingest] and [fractions]")
    result = read_ibm(source, config.ingest)
    truth = pd.DataFrame(
        {
            "transaction_id": result.transactions["transaction_id"],
            "pattern": "",
            "episode_id": "",
        }
    )
    dataset = {
        "id": str(result.transactions["dataset_id"].iloc[0]),
        "kind": "ibm-aml",
        "seed": config.seed,
        "source_file": result.report["source_file"],
        "source_file_sha256": result.report["source_sha256"],
    }
    _save_data(config, run_dir, (result.transactions, result.outcomes, truth), dataset)
    _write_json(run_dir / "import_report.json", result.report)
    _write_csv(result.rejected, run_dir / "rejected.csv")
    return result.report


def load_data(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = [n for n in (*DATA_FILES, *DATA_RECORDS) if not (run_dir / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"no data in {run_dir} (missing {missing}); run `generate` or `import-ibm` first"
        )
    text = {"transaction_id": str, "source_account": str, "destination_account": str}
    transactions = validate_transactions(pd.read_csv(run_dir / "transactions.csv", dtype=text))
    outcomes = validate_outcomes(pd.read_csv(run_dir / "outcomes.csv"))
    truth = pd.read_csv(run_dir / "truth.csv", keep_default_na=False)
    return transactions, outcomes, truth


def load_config(run_dir: Path) -> ExperimentConfig:
    return ExperimentConfig.from_dict(read_json(run_dir / "config.json"))


def load_bounds(run_dir: Path) -> Bounds:
    return bounds_from_json(read_json(run_dir / "splits.json"))


def load_models(run_dir: Path) -> dict:
    return {name: RiskModel.load(run_dir / f"model_{name}.joblib") for name in MODEL_NAMES}


def modelling_table(features: pd.DataFrame, outcomes: pd.DataFrame, bounds: Bounds) -> pd.DataFrame:
    table = features.merge(outcomes, on="transaction_id", how="left", validate="one_to_one")
    table["split"] = assign_split(table["as_of"], bounds)
    return table


def _select_boosted(
    name: str, fit_rows: pd.DataFrame, validation: pd.DataFrame, config: ExperimentConfig
) -> tuple[RiskModel, dict]:
    """Try the predeclared candidates and keep the best on validation labels only."""
    trials, models = [], []
    for params in CANDIDATES[: config.models.candidates]:
        model = train_model(name, fit_rows, fit_rows["is_suspicious"], config.seed, params)
        score = metrics.average_precision(validation["is_suspicious"], model.raw_scores(validation))
        trials.append({"params": params, "validation_average_precision": score})
        models.append(model)
    scores = [t["validation_average_precision"] for t in trials]
    best = max(range(len(trials)), key=lambda i: -1.0 if scores[i] is None else scores[i])
    return models[best], {"candidates": trials, "chosen": best}


def fit_models(table: pd.DataFrame, config: ExperimentConfig, bounds: Bounds) -> tuple[dict, dict]:
    """Fit, select, calibrate and choose operating points without touching test labels."""
    masks = usable_labels(table, bounds)
    threshold_window = table[table["split"] == "threshold"]
    window_days = (bounds["threshold"][1] - bounds["threshold"][0]) / pd.Timedelta(days=1)
    fit_rows, validation = table[masks["train"]], table[masks["calibration"]]
    labelled = table[masks["threshold"]]
    if validation["is_suspicious"].nunique() < 2:
        raise ValueError("calibration window needs both classes among available labels")

    models: dict = {}
    selection: dict = {
        "rows_used": {
            step: {
                "rows": int(mask.sum()),
                "positives": int(table.loc[mask, "is_suspicious"].sum()),
                "excluded_label_not_yet_available": int(((table["split"] == step) & ~mask).sum()),
            }
            for step, mask in masks.items()
        },
        "selection_rule": "highest average precision on the calibration window",
        "model_selection": {},
        "operating_points": {},
    }
    for name in MODEL_NAMES:
        if name == "rules":
            model = RuleModel.create()
            selection["model_selection"][name] = {"rules": dict(RULES), "tuned": False}
        else:
            model, selection["model_selection"][name] = _select_boosted(
                name, fit_rows, validation, config
            )
        model.calibrate(validation, validation["is_suspicious"])
        probabilities = model.calibrated(model.raw_scores(labelled))
        models[name] = model
        selection["operating_points"][name] = {
            "f1": metrics.best_f1_threshold(labelled["is_suspicious"], probabilities),
            "capacity": metrics.capacity_threshold(
                model.calibrated(model.raw_scores(threshold_window)),
                window_days,
                config.evaluation.alerts_per_day,
            ),
        }
        if selection["operating_points"][name]["f1"] is None:
            raise ValueError("threshold window needs a positive label to choose a threshold")
    return models, selection


def predict(models: dict, table: pd.DataFrame) -> pd.DataFrame:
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
    _discard(run_dir, (*TRAINED_FILES, *NEURAL_FILES, *EVALUATION_FILES))
    transactions, outcomes, _ = load_data(run_dir)
    bounds = load_bounds(run_dir)
    stages: dict[str, float] = {}
    with timed(stages, "features"):
        features = build_features(transactions, config.models.history_max_events)
    table = modelling_table(features, outcomes, bounds)
    with timed(stages, "fit_and_select"):
        models, selection = fit_models(table, config, bounds)
    for name, model in models.items():
        model.save(run_dir / f"model_{name}.joblib")
    _write_csv(features, run_dir / "features.csv")
    with timed(stages, "predict"):
        predictions = predict(models, table)
    _write_csv(predictions, run_dir / "predictions.csv")
    _write_json(run_dir / "selection.json", selection)
    _write_json(
        run_dir / "resources.json",
        {
            "events": int(len(transactions)),
            "seconds": stages,
            "peak_process_memory_mb": peak_memory_mb(),
        },
    )


def _optional(name: str):
    """Import a model module that needs the optional graph dependencies."""
    try:
        return importlib.import_module(f".models.{name}", __package__)
    except ImportError as error:
        raise ValueError(
            "neural models need the optional dependencies: uv sync --extra graph"
        ) from error


@dataclass
class _Addition:
    """What a neural model needs from a trained run: tables, masks and labels in event order."""

    config: ExperimentConfig
    transactions: pd.DataFrame
    bounds: Bounds
    table: pd.DataFrame
    masks: dict
    labels: np.ndarray

    @property
    def scored(self) -> np.ndarray:
        """Positions of every event after the training window."""
        return np.flatnonzero(self.table["split"].isin(["calibration", "threshold", "test"]))


def _prepare_addition(run_dir: Path, name: str) -> _Addition:
    missing = [n for n in ("features.csv", "selection.json") if not (run_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"run `train` first: {missing} not found in {run_dir}")
    config = load_config(run_dir)
    _discard(run_dir, (f"model_{name}.pt", f"{name}_history.json", *EVALUATION_FILES))
    transactions, outcomes, _ = load_data(run_dir)
    bounds = load_bounds(run_dir)
    table = modelling_table(
        transactions[["transaction_id", "timestamp"]].rename(columns={"timestamp": "as_of"}),
        outcomes,
        bounds,
    )
    return _Addition(
        config,
        transactions,
        bounds,
        table,
        usable_labels(table, bounds),
        table["is_suspicious"].to_numpy(),
    )


def _add_model(
    run_dir: Path,
    name: str,
    addition: _Addition,
    model,
    raw: np.ndarray,
    record: dict,
    history: list[dict],
    stages: dict[str, float],
) -> dict:
    """Calibrate a neural model on the same windows as the others and save its predictions.

    ``raw`` holds scores for ``addition.scored``.
    """
    scored = addition.scored
    split = addition.table["split"].to_numpy()[scored]
    labels = addition.labels[scored]
    usable = {
        step: addition.masks[step].to_numpy()[scored] for step in ("calibration", "threshold")
    }
    calibrator = platt_fit(raw[usable["calibration"]], pd.Series(labels[usable["calibration"]]))
    if calibrator is None:
        raise ValueError("calibration window needs both classes among available labels")
    model.platt = (float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))
    probability = model.calibrated(raw)

    lo, hi = addition.bounds["threshold"]
    selection = read_json(run_dir / "selection.json")
    selection["operating_points"][name] = {
        "f1": metrics.best_f1_threshold(
            labels[usable["threshold"]], probability[usable["threshold"]]
        ),
        "capacity": metrics.capacity_threshold(
            probability[split == "threshold"],
            (hi - lo) / pd.Timedelta(days=1),
            addition.config.evaluation.alerts_per_day,
        ),
    }
    best = max(history, key=lambda h: h["validation_average_precision"] or -1.0)
    selection["model_selection"][name] = record | {
        "chosen_epoch": best["epoch"],
        "epochs_run": len(history),
        "validation_average_precision": best["validation_average_precision"],
    }

    predictions = pd.read_csv(run_dir / "predictions.csv")
    added = pd.DataFrame(
        {
            "transaction_id": addition.table["transaction_id"].to_numpy()[scored],
            "model": name,
            "split": split,
            "raw_score": raw,
            "calibrated_probability": probability,
            "model_version": model.version,
            "scoring_ms": stages[f"{name}_predict"] * 1000 / len(scored),
        }
    )
    model.save(run_dir / f"model_{name}.pt")
    _write_csv(
        pd.concat([predictions[predictions["model"] != name], added], ignore_index=True),
        run_dir / "predictions.csv",
    )
    _write_json(run_dir / "selection.json", selection)
    _write_json(run_dir / f"{name}_history.json", {"epochs": history})
    resources = read_json(run_dir / "resources.json")
    resources["seconds"].update(stages)
    resources[f"{name}_peak_process_memory_mb"] = peak_memory_mb()
    _write_json(run_dir / "resources.json", resources)
    return selection["model_selection"][name]


def train_gnn(run_dir: Path, settings: dict | None = None) -> dict:
    """Add the graph network to an already trained run, on the same splits and label rules.

    ``settings`` overrides fields of ``GnnConfig`` (used by tests to keep training short).
    """
    gnn = _optional("gnn")
    addition = _prepare_addition(run_dir, "gnn")
    stages: dict[str, float] = {}
    with timed(stages, "gnn_index"):
        index = gnn.EventIndex(addition.transactions)

    def rows(step: str) -> tuple[np.ndarray, np.ndarray]:
        chosen = np.flatnonzero(addition.masks[step])
        return chosen, addition.labels[chosen]

    config = gnn.GnnConfig(seed=addition.config.seed, **(settings or {}))
    with timed(stages, "gnn_fit"):
        model, history = gnn.train_gnn_model(index, *rows("train"), *rows("calibration"), config)
    with timed(stages, "gnn_predict"):
        raw = model.score(index, addition.scored)
    record = {"config": config.to_dict()}
    return _add_model(run_dir, "gnn", addition, model, raw, record, history, stages)


def train_temporal(run_dir: Path, settings: dict | None = None) -> dict:
    """Add the temporal memory model to an already trained run."""
    temporal = _optional("temporal")
    addition = _prepare_addition(run_dir, "temporal")
    stages: dict[str, float] = {}
    config = temporal.TemporalConfig(seed=addition.config.seed, **(settings or {}))
    with timed(stages, "temporal_fit"):
        model, history = temporal.train_temporal_model(
            addition.transactions,
            addition.labels,
            addition.masks["train"].to_numpy(),
            addition.masks["calibration"].to_numpy(),
            config,
        )
    with timed(stages, "temporal_predict"):
        # One pass from an empty memory: earlier history builds state without any label.
        raw = model.score(model.stream(addition.transactions))[addition.scored]
    record = {"config": config.to_dict()}
    return _add_model(run_dir, "temporal", addition, model, raw, record, history, stages)


def measure_latency(transactions: pd.DataFrame, models: dict, events: int, max_events: int) -> dict:
    """Single-event replay latency: feature computation plus one model call."""
    warmup = 50
    batches = list(iter_batches(transactions))
    measured = sum(len(b) for b in batches)
    skip = max(0, measured - events - warmup)
    state = HistoryState(max_events)
    samples: dict[str, list[float]] = {name: [] for name in models}
    seen = 0
    for batch in batches:
        if seen < skip:
            for tx in batch:
                state.update(tx)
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
        "scope": "computing the full feature set (the same for every model) plus one calibrated "
        "model call, in process",
        "batch_size": 1,
        "warmup_events": warmup,
    }
    for name, values in samples.items():
        result[name] = {
            "events": len(values),
            "p50_ms": round(float(np.percentile(values, 50)), 3) if values else None,
            "p95_ms": round(float(np.percentile(values, 95)), 3) if values else None,
            "events_per_second": round(1000 / float(np.mean(values)), 1) if values else None,
        }
    return result


def _split_summary(table: pd.DataFrame, bounds: Bounds) -> list[dict]:
    rows = []
    for name, (lo, hi) in bounds.items():
        part = table[table["split"] == name]
        rows.append(
            {
                "split": name,
                "from": lo.isoformat(),
                "to_exclusive": hi.isoformat(),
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
        "top_k_per_period": [metrics.top_k_per_period(part, k) for k in config.evaluation.top_k],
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

    # Pattern slices need generator truth, which imported data does not provide.
    patterns = []
    for pattern in SUSPICIOUS_PATTERNS:
        sub = part[(part["pattern"] == pattern) & (part["label"] == 1)]
        if sub.empty:
            continue
        hit = sub[sub["score"] >= cut]
        patterns.append(
            {
                "pattern": pattern,
                "positives": int(len(sub)),
                "recall_at_f1_threshold": len(hit) / len(sub),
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
    config = load_config(run_dir)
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
    moments = pd.to_datetime(part["as_of"], utc=True)
    part["period"] = moments.dt.floor(f"{config.evaluation.period_hours}h").astype(str)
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


def environment() -> dict:
    """Code revision, library versions and hardware, recorded next to measured results."""
    libraries = ["numpy", "pandas", "scikit-learn", "networkx", "plotly", "streamlit"]
    for optional in ("torch", "torch-geometric"):
        try:
            version(optional)
        except PackageNotFoundError:
            continue
        libraries.append(optional)
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_revision": _code_revision(),
        "dependencies": {
            "python": platform.python_version(),
            **{name: version(name) for name in libraries},
        },
        "hardware": {
            "system": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
    }


def evaluate(run_dir: Path) -> dict:
    """Compute metrics from the saved predictions and write metrics.json and manifest.json."""
    config = load_config(run_dir)
    dataset = read_json(run_dir / "dataset.json")
    bounds = load_bounds(run_dir)
    transactions, outcomes, _ = load_data(run_dir)
    features = pd.read_csv(run_dir / "features.csv")
    features["as_of"] = pd.to_datetime(features["as_of"], utc=True)
    table = modelling_table(features, outcomes, bounds)
    selection = read_json(run_dir / "selection.json")
    models = load_models(run_dir)

    feature_models = dict(models)
    neural = [n for n in NEURAL_MODELS if (run_dir / f"model_{n}.pt").exists()]
    if "gnn" in neural:
        models["gnn"] = _optional("gnn").GnnModel.load(run_dir / "model_gnn.pt")
    if "temporal" in neural:
        temporal = _optional("temporal")
        models["temporal"] = temporal.TemporalModel.load(run_dir / "model_temporal.pt")

    accounts = pd.concat([transactions["source_account"], transactions["destination_account"]])
    result: dict = {
        "dataset": {
            **dataset,
            "events": int(len(transactions)),
            "positives": int(outcomes["is_suspicious"].sum()),
            "accounts": int(accounts.nunique()),
            "currencies": int(transactions["currency"].nunique()),
        },
        "splits": _split_summary(table, bounds),
        "selection": selection,
        "average_precision_definition": "sklearn average_precision_score (step-wise, "
        "not trapezoidal)",
        "period_hours": config.evaluation.period_hours,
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
        column = part[["transaction_id", "period", "label", "score"]].rename(
            columns={"score": name}
        )
        joined = (
            column
            if joined is None
            else joined.merge(
                column, on=["transaction_id", "period", "label"], validate="one_to_one"
            )
        )
    result["confidence"] = metrics.block_bootstrap(
        joined,
        list(models),
        config.evaluation.bootstrap_resamples,
        config.seed,
        config.evaluation.period_hours,
    )
    result["latency"] = measure_latency(
        transactions,
        feature_models,
        config.evaluation.latency_events,
        config.models.history_max_events,
    )
    notes = {}
    if "gnn" in neural:
        gnn = _optional("gnn")
        result["latency"]["gnn"] = gnn.measure_latency(
            models["gnn"], gnn.EventIndex(transactions), config.evaluation.latency_events
        )
        notes["gnn"] = (
            "sampling the neighbourhood from a prebuilt in-memory index plus one forward pass"
        )
    if "temporal" in neural:
        started = time.perf_counter()
        models["temporal"].score(models["temporal"].stream(transactions))
        elapsed = time.perf_counter() - started
        result["latency"]["temporal"] = {
            "events": int(len(transactions)),
            "p50_ms": None,
            "p95_ms": None,
            "events_per_second": round(len(transactions) / elapsed, 1),
        }
        notes["temporal"] = (
            "throughput of one bucketed replay of the whole dataset; events are processed in "
            "buckets, so there is no per-event percentile"
        )
    if notes:
        result["latency"]["notes"] = notes
    _write_json(run_dir / "metrics.json", result)

    outputs = sorted(
        {*DATA_FILES, *DATA_RECORDS, *TRAINED_FILES, "metrics.json", "manifest.json"}
        | {name for name in (*IMPORT_FILES, *NEURAL_FILES) if (run_dir / name).exists()}
    )
    manifest = {
        **environment(),
        "dataset": dataset,
        "source_sha256": _checksum(run_dir),
        "seed": config.seed,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "split_boundaries": bounds_to_json(bounds),
        "config": config.to_dict(),
        "resources": read_json(run_dir / "resources.json"),
        "outputs": outputs,
    }
    _write_json(run_dir / "manifest.json", manifest)
    return result


def is_complete(run_dir: Path) -> bool:
    """All artefacts exist and were evaluated against the data now in the directory."""
    names = (*DATA_FILES, *DATA_RECORDS, *TRAINED_FILES, "metrics.json", "manifest.json")
    if not all((run_dir / n).exists() for n in names):
        return False
    return read_json(run_dir / "manifest.json")["source_sha256"] == _checksum(run_dir)


def data_checksum(run_dir: Path) -> str:
    """Identifies the observed events in a run."""
    return _checksum(run_dir)


def _checksum(run_dir: Path) -> str:
    return hashlib.sha256((run_dir / "transactions.csv").read_bytes()).hexdigest()
