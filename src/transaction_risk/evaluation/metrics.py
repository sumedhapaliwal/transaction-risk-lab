"""Metrics computed from saved prediction rows.

Undefined quantities (for example precision with no alerts, or any recall with no positives) are
returned as ``None`` rather than zero or one.

"Average precision" is scikit-learn's ``average_precision_score``: the step-wise sum of precision
weighted by the increase in recall. It is not a trapezoidal PR-AUC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve


def average_precision(labels, scores) -> float | None:
    labels = np.asarray(labels)
    if labels.sum() == 0:
        return None
    return float(average_precision_score(labels, scores))


def pr_points(labels, scores) -> list[dict]:
    """Precision-recall curve vertices.

    Only the first and last point of each recall level are kept, which draws the same step curve
    with far fewer points.
    """
    labels = np.asarray(labels)
    if labels.sum() == 0:
        return []
    precision, recall, _ = precision_recall_curve(labels, scores)
    changes = recall[1:] != recall[:-1]
    keep = np.r_[True, changes] | np.r_[changes, True]
    return [
        {"recall": float(r), "precision": float(p)}
        for p, r in zip(precision[keep], recall[keep], strict=True)
    ]


def at_threshold(labels, scores, threshold: float) -> dict:
    labels = np.asarray(labels)
    alerts = np.asarray(scores) >= threshold
    tp = int((alerts & (labels == 1)).sum())
    fp = int((alerts & (labels == 0)).sum())
    positives = int(labels.sum())
    return {
        "threshold": float(threshold),
        "alerts": int(alerts.sum()),
        "true_positives": tp,
        "false_alerts": fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
    }


def best_f1_threshold(labels, scores) -> float | None:
    """Score threshold with the highest F1. Ties resolve to the higher threshold."""
    labels = np.asarray(labels)
    if labels.sum() == 0:
        return None
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def capacity_threshold(scores, days: float, alerts_per_day: int) -> float:
    """Threshold that would have produced about ``alerts_per_day`` alerts on these scores."""
    ordered = np.sort(np.asarray(scores))[::-1]
    index = min(len(ordered) - 1, max(0, int(round(days * alerts_per_day)) - 1))
    return float(ordered[index])


def top_k_per_period(frame: pd.DataFrame, k: int) -> dict:
    """Review the ``k`` highest scores of each completed period (a day by default).

    This is an offline prioritisation measure: it needs the whole period's scores, so it is not a
    real-time alerting rule. ``frame`` needs transaction_id, period, score and label.
    """
    ranked = frame.sort_values(
        ["period", "score", "transaction_id"], ascending=[True, False, True], kind="mergesort"
    )
    reviewed = ranked.groupby("period", sort=False).head(k)
    tp = int(reviewed["label"].sum())
    positives = int(frame["label"].sum())
    return {
        "k": k,
        "periods": int(frame["period"].nunique()),
        "reviewed": int(len(reviewed)),
        "true_positives": tp,
        "precision": tp / len(reviewed) if len(reviewed) else None,
        "recall": tp / positives if positives else None,
    }


def brier(labels, probabilities) -> float:
    return float(brier_score_loss(np.asarray(labels), np.asarray(probabilities), pos_label=1))


def calibration_bins(labels, probabilities, edges=(0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1)):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    index = np.clip(np.searchsorted(edges, probabilities, side="right") - 1, 0, len(edges) - 2)
    bins = []
    for i in range(len(edges) - 1):
        member = index == i
        if member.any():
            bins.append(
                {
                    "from": float(edges[i]),
                    "to": float(edges[i + 1]),
                    "count": int(member.sum()),
                    "mean_predicted": float(probabilities[member].mean()),
                    "observed_rate": float(labels[member].mean()),
                }
            )
    return bins


# Below this many resampling blocks an interval would be meaningless and is not reported.
MIN_BOOTSTRAP_BLOCKS = 5


def block_bootstrap(
    frame: pd.DataFrame,
    score_columns: list[str],
    resamples: int = 500,
    seed: int = 0,
    period_hours: int = 24,
) -> dict:
    """95% intervals for average precision by resampling whole periods with replacement.

    Periods are the resampling unit because events close in time (and within an episode) are
    dependent. Intervals are also given for every paired difference ``later minus earlier``.
    """
    rng = np.random.default_rng(seed)
    groups = [g for _, g in frame.groupby("period", sort=True)]
    pairs = [(a, b) for i, a in enumerate(score_columns) for b in score_columns[i + 1 :]]
    samples: dict[str, list[float]] = {c: [] for c in score_columns}
    differences: dict[tuple[str, str], list[float]] = {pair: [] for pair in pairs}
    enough = len(groups) >= MIN_BOOTSTRAP_BLOCKS
    for _ in range(resamples if enough else 0):
        chosen = rng.integers(0, len(groups), len(groups))
        sample = pd.concat([groups[i] for i in chosen], ignore_index=True)
        values = {c: average_precision(sample["label"], sample[c]) for c in score_columns}
        if any(v is None for v in values.values()):
            continue
        for column, value in values.items():
            samples[column].append(value)
        for a, b in pairs:
            differences[(a, b)].append(values[b] - values[a])

    def interval(values: list[float]) -> list[float] | None:
        if not values:
            return None
        return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]

    block = "calendar days" if period_hours == 24 else f"{period_hours}-hour periods"
    return {
        "method": f"percentile bootstrap over whole {block}",
        "resamples": resamples,
        "blocks": len(groups),
        "seed": seed,
        "note": None if enough else f"fewer than {MIN_BOOTSTRAP_BLOCKS} blocks: no intervals",
        "average_precision_95": {c: interval(v) for c, v in samples.items()},
        "differences_95": {f"{b} minus {a}": interval(v) for (a, b), v in differences.items()},
    }
