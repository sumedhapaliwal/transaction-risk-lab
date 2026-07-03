"""Temporal correctness of historical features."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from transaction_risk.data.contracts import Transaction, validate_transactions
from transaction_risk.features import HistoryState, build_features
from transaction_risk.replay.snapshot import stream_scores

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def tx(number, source, destination, minutes, amount=1000):
    stamp = T0 + pd.Timedelta(minutes=minutes)
    return Transaction(f"T{number}", source, destination, stamp, amount, "USD", "ach", "test")


def frame(events):
    return pd.DataFrame(
        [{f: getattr(e, f) for f in Transaction.__dataclass_fields__} for e in events]
    )


def test_future_events_do_not_change_earlier_features_or_scores(data, models):
    transactions = data[0]
    cut = len(transactions) * 2 // 3
    cut_time = transactions["timestamp"].iloc[cut]
    past = transactions[transactions["timestamp"] <= cut_time]
    full = build_features(transactions)
    partial = build_features(past)
    pd.testing.assert_frame_equal(full.head(len(partial)), partial)
    for model in models.values():
        np.testing.assert_array_equal(
            model.raw_scores(full.head(len(partial))), model.raw_scores(partial)
        )


def test_same_timestamp_rows_are_order_independent_and_blind_to_each_other():
    events = [
        tx(0, "A", "B", 0),
        tx(1, "B", "C", 10),
        tx(2, "C", "A", 10),
        tx(3, "A", "C", 10),
    ]
    forward = build_features(frame(events)).set_index("transaction_id")
    backward = build_features(frame(events[::-1])).set_index("transaction_id")
    pd.testing.assert_frame_equal(forward, backward.loc[forward.index])
    # T3 shares its timestamp with C->A, so it must not count it as history.
    assert forward.loc["T3", "reverse_pair_count_30d"] == 0
    shuffled = HistoryState()
    shuffled.score_batch(events[:1])
    a = shuffled.score_batch([events[3], events[2], events[1]])
    np.testing.assert_allclose(
        [a[0][k] for k in sorted(a[0])],
        [forward.loc["T3", k] for k in sorted(a[0])],
    )


def test_batch_features_equal_streaming_features(data, models):
    transactions = data[0]
    batch = build_features(transactions).set_index("transaction_id")
    start = transactions["timestamp"].iloc[len(transactions) - 200]
    scored = stream_scores(transactions, models["graph"], transactions["timestamp"].max(), start)
    expected = models["graph"].raw_scores(batch.loc[scored["transaction_id"]])
    np.testing.assert_allclose(scored["raw_score"], expected)


def test_duplicate_events_are_not_counted_twice():
    state = HistoryState()
    first = tx(0, "A", "B", 0)
    assert state.update(first) is True
    assert state.update(first) is False
    values = state.features(tx(1, "A", "B", 5))
    assert values["src_out_count_30d"] == 1
    assert values["src_out_sum_7d"] == 10.0
    assert values["pair_count_30d"] == 1


def test_remembered_ids_are_bounded_and_stale_redelivery_is_refused():
    state = HistoryState()
    first = tx(0, "A", "B", 0)
    state.update(first)
    state.update(tx(1, "A", "B", 60 * 24 * 31))
    assert len(state._applied) == 1
    with pytest.raises(ValueError, match="order"):
        state.update(first)


def test_cold_start_values_are_deterministic():
    values = HistoryState().features(tx(0, "A", "B", 0))
    assert values["src_is_new"] == 1
    assert values["dst_is_new"] == 1
    assert values["is_new_pair"] == 1
    assert values["src_out_count_30d"] == 0
    assert np.isnan(values["src_mean_out_amount_30d"])
    assert np.isnan(values["src_seconds_since_activity"])


def test_windows_expire_and_cycles_are_detected():
    state = HistoryState()
    state.update(tx(0, "B", "C", 0))
    state.update(tx(1, "C", "D", 1))
    state.update(tx(2, "D", "A", 2))
    closing = state.features(tx(3, "A", "B", 3))
    assert closing["paths_dst_to_src_3hop_7d"] == 1
    month_later = state.features(tx(4, "A", "B", 60 * 24 * 40))
    assert month_later["paths_dst_to_src_3hop_7d"] == 0
    assert month_later["src_in_count_7d"] == 0


def test_out_of_order_events_are_refused():
    state = HistoryState()
    state.update(tx(0, "A", "B", 10))
    with pytest.raises(ValueError, match="order"):
        state.features(tx(1, "A", "B", 5))


def test_build_features_accepts_unsorted_input():
    events = [tx(1, "A", "B", 10), tx(0, "A", "B", 0)]
    table = build_features(frame(events))
    assert list(table["transaction_id"]) == ["T0", "T1"]
    assert list(validate_transactions(frame(events))["transaction_id"]) == ["T0", "T1"]


def test_amounts_in_different_currencies_are_never_added():
    state = HistoryState()
    state.update(tx(0, "X", "A", 0, amount=5000))
    euro = replace(tx(1, "Y", "A", 1, amount=7000), currency="EUR")
    state.update(euro)
    values = state.features(tx(2, "A", "B", 2, amount=2500))
    assert values["src_in_count_7d"] == 2
    assert values["src_unique_in_2d"] == 2
    assert values["src_in_sum_2d"] == 50.0
    assert values["src_inflow_to_amount_2d"] == 2.0
    bitcoin = replace(tx(3, "A", "B", 3, amount=150_000_000), currency="BTC")
    assert state.features(bitcoin)["amount"] == 1.5
    assert state.features(bitcoin)["src_in_sum_2d"] == 0.0


def test_history_per_account_is_capped():
    state = HistoryState(max_events=3)
    for i in range(10):
        state.update(tx(i, "A", f"B{i}", i))
    values = state.features(tx(99, "A", "Z", 20))
    assert values["src_out_count_30d"] == 3
    assert values["src_unique_out_30d"] == 3
