"""Neighbourhood cut-off used by the graph network. Needs no deep-learning libraries."""

import numpy as np
import pandas as pd

from transaction_risk.models.temporal_context import EventIndex, NeighbourConfig

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def frame(rows):
    return pd.DataFrame(
        [
            {
                "transaction_id": f"T{n}",
                "source_account": source,
                "destination_account": destination,
                "timestamp": T0 + pd.Timedelta(minutes=minutes),
                "amount_minor": 100 + n,
                "currency": "USD",
                "payment_type": "ach",
                "dataset_id": "test",
            }
            for n, (source, destination, minutes) in enumerate(rows)
        ]
    )


def ids(index, context):
    return set(index.frame["transaction_id"].iloc[context.events])


def test_only_strictly_earlier_events_and_never_the_target():
    index = EventIndex(
        frame(
            [
                ("A", "B", 0),
                ("B", "C", 1),
                ("A", "B", 5),  # same minute as the target
                ("A", "B", 5),  # the target
                ("B", "A", 9),  # later
            ]
        )
    )
    context = index.context(index.position["T3"], NeighbourConfig())
    assert ids(index, context) == {"T0", "T1"}


def test_repeated_transfers_stay_separate_edges():
    index = EventIndex(frame([("A", "B", 0), ("A", "B", 1), ("A", "B", 2), ("A", "B", 3)]))
    context = index.context(3, NeighbourConfig())
    assert context.edges.shape == (2, 3)
    assert context.edges.tolist() == [[0, 0, 0], [1, 1, 1]]


def test_window_and_fan_out_limits():
    day = 24 * 60
    rows = [("X", "A", 0)] + [("X", "A", 30 * day + i) for i in range(10)]
    index = EventIndex(frame([*rows, ("A", "B", 30 * day + 60)]))
    small = NeighbourConfig(first_hop=3, second_hop=0)
    context = index.context(len(index) - 1, small)
    assert ids(index, context) == {"T8", "T9", "T10"}
    wide = index.context(len(index) - 1, NeighbourConfig(first_hop=100))
    assert "T0" not in ids(index, wide)  # older than the window


def test_future_events_do_not_change_any_context(data):
    transactions = data[0]
    cut = len(transactions) * 2 // 3
    past = transactions[transactions["timestamp"] <= transactions["timestamp"].iloc[cut]]
    full, partial = EventIndex(transactions), EventIndex(past)
    config = NeighbourConfig()
    for target in range(0, len(partial), 97):
        a, b = full.context(target, config), partial.context(target, config)
        np.testing.assert_array_equal(a.events, b.events)
        np.testing.assert_array_equal(a.edges, b.edges)
        if len(a.events):
            assert full.seconds[a.events].max() < full.seconds[target]
