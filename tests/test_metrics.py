"""Hand-checkable metric examples."""

import pandas as pd
import pytest

from transaction_risk.evaluation import metrics

LABELS = [1, 0, 1, 0, 0]
SCORES = [0.9, 0.8, 0.7, 0.2, 0.1]


def test_average_precision():
    # Positives at ranks 1 and 3: (1/1 + 2/3) / 2
    assert metrics.average_precision(LABELS, SCORES) == pytest.approx(5 / 6)


def test_pr_points_keep_the_ends_of_each_recall_level():
    labels = [1, 0, 0, 0, 1]
    points = metrics.pr_points(labels, [0.9, 0.8, 0.7, 0.6, 0.5])
    levels = [p["recall"] for p in points]
    assert levels == [1.0, 0.5, 0.5, 0.0]
    assert [p["precision"] for p in points] == [0.4, 0.25, 1.0, 1.0]


def test_at_threshold():
    result = metrics.at_threshold(LABELS, SCORES, 0.75)
    assert (result["alerts"], result["true_positives"], result["false_alerts"]) == (2, 1, 1)
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5


def test_undefined_values_are_none():
    assert metrics.average_precision([0, 0], [0.1, 0.2]) is None
    assert metrics.at_threshold([0, 0], [0.1, 0.2], 0.5)["precision"] is None
    assert metrics.at_threshold([0, 0], [0.1, 0.2], 0.5)["recall"] is None
    assert metrics.best_f1_threshold([0, 0], [0.1, 0.2]) is None


def test_best_f1_and_capacity_thresholds():
    assert metrics.best_f1_threshold(LABELS, SCORES) == 0.7
    assert metrics.capacity_threshold(SCORES, days=1, alerts_per_day=2) == 0.8


def test_top_k_per_period():
    frame = pd.DataFrame(
        {
            "transaction_id": list("abcdef"),
            "period": ["d1"] * 3 + ["d2"] * 3,
            "score": [0.9, 0.5, 0.1, 0.8, 0.7, 0.6],
            "label": [1, 0, 1, 0, 0, 1],
        }
    )
    result = metrics.top_k_per_period(frame, 1)
    assert (result["reviewed"], result["true_positives"]) == (2, 1)
    assert result["precision"] == 0.5
    assert result["recall"] == pytest.approx(1 / 3)


def test_brier():
    assert metrics.brier([1, 0], [0.8, 0.4]) == pytest.approx((0.04 + 0.16) / 2)


def test_bootstrap_refuses_to_give_intervals_from_too_few_blocks():
    frame = pd.DataFrame({"period": ["a", "a", "b", "b"], "label": [1, 0, 1, 0], "m": SCORES[:4]})
    result = metrics.block_bootstrap(frame, ["m"], resamples=10)
    assert result["average_precision_95"]["m"] is None
    assert "no intervals" in result["note"]
