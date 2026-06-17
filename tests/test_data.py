import pandas as pd
import pytest

from transaction_risk.data.contracts import DataValidationError, validate_transactions
from transaction_risk.data.generator import SUSPICIOUS_PATTERNS, generate


def test_generator_is_deterministic(small_config):
    first = generate(small_config.generator)
    second = generate(small_config.generator)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_generator_tables_are_consistent(data, small_config):
    transactions, outcomes, truth = data
    assert list(transactions["transaction_id"]) == list(outcomes["transaction_id"])
    assert transactions["timestamp"].is_monotonic_increasing
    end = transactions["timestamp"].min().normalize() + pd.Timedelta(
        days=small_config.generator.days
    )
    assert (transactions["timestamp"] < end).all()
    assert (outcomes["label_available_at"] > transactions["timestamp"]).all()
    assert set(SUSPICIOUS_PATTERNS) <= set(truth["pattern"])
    suspicious = truth.loc[outcomes["is_suspicious"] == 1, "pattern"]
    assert set(suspicious) <= set(SUSPICIOUS_PATTERNS)
    assert 0 < outcomes["is_suspicious"].mean() < 0.15
    # Labels and generator truth never travel with the observed records.
    assert not {"is_suspicious", "pattern", "episode_id"} & set(transactions.columns)


def test_time_of_day_does_not_mark_follow_on_transfers(small_config):
    transactions, outcomes, _ = generate(small_config.generator)
    night = transactions["timestamp"].dt.hour < 6
    positive = outcomes["is_suspicious"] == 1
    assert abs(night[positive].mean() - night[~positive].mean()) < 0.05


def test_identical_duplicates_dropped_and_conflicts_rejected(data):
    transactions = data[0].head(20)
    doubled = pd.concat([transactions, transactions.head(3)])
    assert len(validate_transactions(doubled)) == 20
    conflicting = transactions.head(1).assign(amount_minor=lambda f: f["amount_minor"] + 1)
    with pytest.raises(DataValidationError, match="conflicting"):
        validate_transactions(pd.concat([transactions, conflicting]))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"amount_minor": 10.5}, "integer"),
        ({"amount_minor": 0}, "positive"),
        ({"payment_type": "cheque"}, "payment types"),
        ({"currency": "EUR"}, "currencies"),
    ],
)
def test_invalid_records_are_rejected(data, change, message):
    frame = data[0].head(5).copy()
    for column, value in change.items():
        if column == "currency":
            frame.loc[frame.index[0], column] = value
        else:
            frame[column] = value
    with pytest.raises(DataValidationError, match=message):
        validate_transactions(frame)
