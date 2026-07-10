"""Historical state and feature definitions shared by training and replay.

Rule: features for an event are computed from events with a strictly earlier timestamp. All events
sharing a timestamp are scored against the same preceding state, and only then added to it.

State is bounded: per-account events and the IDs used to ignore redelivered events are retained
only for the longest window (30 days), and each account keeps at most ``max_events`` transfers in
each direction, so counts for very busy accounts saturate at that limit. A redelivery older than the
window is refused as out of order.

Amounts in different currencies are never added together: monetary aggregates include only history
in the currency of the event being scored. Counts and relationship features include all currencies.
Labels never enter this module.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterable

import pandas as pd

from ..data.contracts import (
    CURRENCIES,
    PAYMENT_TYPES,
    Transaction,
    minor_units,
    validate_transactions,
)

FEATURE_SCHEMA_VERSION = "f2"

DAY = 86_400
MAX_WINDOW = 30 * DAY
CYCLE_WINDOW = 7 * DAY
# Upper bound on neighbours expanded per node in multi-hop searches.
FANOUT_CAP = 40
MAX_EVENTS_PER_ACCOUNT = 1000
# Recorded for every event; a model uses it only when the training data has several currencies.
CURRENCY_FEATURE = "currency_code"

# Attributes of the event and aggregates of each endpoint's own account history.
TABULAR_FEATURES = (
    "amount",
    "log_amount",
    "hour",
    "day_of_week",
    "payment_type_code",
    "src_out_count_1d",
    "src_out_count_7d",
    "src_out_count_30d",
    "src_out_sum_7d",
    "src_in_count_7d",
    "src_in_sum_2d",
    "src_inflow_to_amount_2d",
    "src_mean_out_amount_30d",
    "amount_to_src_mean",
    "src_seconds_since_activity",
    "src_is_new",
    "dst_in_count_1d",
    "dst_in_count_7d",
    "dst_in_count_30d",
    "dst_in_sum_7d",
    "dst_out_count_7d",
    "dst_out_sum_2d",
    "dst_seconds_since_activity",
    "dst_is_new",
)

# Aggregates that depend on who is connected to whom.
GRAPH_FEATURES = (
    "src_unique_out_30d",
    "src_unique_in_2d",
    "src_unique_in_7d",
    "dst_unique_in_2d",
    "dst_unique_in_7d",
    "dst_unique_out_30d",
    "pair_count_30d",
    "is_new_pair",
    "reverse_pair_count_30d",
    "common_neighbours_30d",
    "paths_dst_to_src_2hop_7d",
    "paths_dst_to_src_3hop_7d",
    "src_upstream_accounts_7d",
    "dst_shared_upstream_7d",
)


Event = tuple[int, str, int, str]  # time, counterparty, amount in minor units, currency


class _Account:
    __slots__ = ("out", "inn", "last_seen")

    def __init__(self, max_events: int = MAX_EVENTS_PER_ACCOUNT) -> None:
        self.out: deque[Event] = deque(maxlen=max_events)
        self.inn: deque[Event] = deque(maxlen=max_events)
        self.last_seen: int | None = None

    def prune(self, now: int) -> None:
        floor = now - MAX_WINDOW
        for events in (self.out, self.inn):
            while events and events[0][0] < floor:
                events.popleft()


def _within(events: Iterable[Event], since: int) -> list[Event]:
    return [e for e in events if e[0] >= since]


def _parties(events: Iterable[Event], since: int) -> set[str]:
    return {e[1] for e in events if e[0] >= since}


def _total(events: Iterable[Event], since: int, currency: str) -> float:
    """Sum of amounts in ``currency`` since a time, in whole units."""
    return sum(e[2] for e in events if e[0] >= since and e[3] == currency) / minor_units(currency)


def epoch_seconds(stamp: pd.Timestamp) -> int:
    return int(stamp.timestamp())


class HistoryState:
    """Rolling account history. Feed events in non-decreasing timestamp order."""

    def __init__(self, max_events: int = MAX_EVENTS_PER_ACCOUNT) -> None:
        self._accounts: defaultdict[str, _Account] = defaultdict(lambda: _Account(max_events))
        self._applied: set[str] = set()
        self._applied_order: deque[tuple[int, str]] = deque()
        self._clock = 0

    def _account(self, name: str, now: int) -> _Account:
        account = self._accounts.get(name)
        if account is None:
            return _Account()
        account.prune(now)
        return account

    def _neighbours(self, name: str, now: int, direction: str) -> set[str]:
        events = getattr(self._account(name, now), direction)
        return _parties(events, now - CYCLE_WINDOW)

    def features(self, tx: Transaction) -> dict[str, float]:
        """Feature values for ``tx`` from the state built so far. Does not add ``tx``."""
        now = epoch_seconds(tx.timestamp)
        if now < self._clock:
            raise ValueError("events must be processed in non-decreasing timestamp order")
        source, destination = tx.source_account, tx.destination_account
        src = self._account(source, now)
        dst = self._account(destination, now)
        currency = tx.currency
        amount = tx.amount_minor / minor_units(currency)

        d1, d2, d7, d30 = now - DAY, now - 2 * DAY, now - CYCLE_WINDOW, now - MAX_WINDOW
        src_out_30 = _within(src.out, d30)
        src_in_sum = _total(src.inn, d2, currency)
        same = sum(1 for e in src_out_30 if e[3] == currency)
        total_out = sum(e[2] for e in src_out_30 if e[3] == currency)
        mean_out = total_out / same / minor_units(currency) if same else None

        values: dict[str, float] = {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "hour": float(tx.timestamp.hour),
            "day_of_week": float(tx.timestamp.day_of_week),
            "payment_type_code": float(PAYMENT_TYPES.index(tx.payment_type)),
            CURRENCY_FEATURE: float(CURRENCIES.index(currency)),
            "src_out_count_1d": len(_within(src.out, d1)),
            "src_out_count_7d": len(_within(src.out, d7)),
            "src_out_count_30d": len(src_out_30),
            "src_out_sum_7d": _total(src.out, d7, currency),
            "src_in_count_7d": len(_within(src.inn, d7)),
            "src_in_sum_2d": src_in_sum,
            "src_inflow_to_amount_2d": src_in_sum / amount,
            "src_mean_out_amount_30d": math.nan if mean_out is None else mean_out,
            "amount_to_src_mean": math.nan if mean_out is None else amount / mean_out,
            "src_seconds_since_activity": math.nan
            if src.last_seen is None
            else now - src.last_seen,
            "src_is_new": float(src.last_seen is None),
            "dst_in_count_1d": len(_within(dst.inn, d1)),
            "dst_in_count_7d": len(_within(dst.inn, d7)),
            "dst_in_count_30d": len(_within(dst.inn, d30)),
            "dst_in_sum_7d": _total(dst.inn, d7, currency),
            "dst_out_count_7d": len(_within(dst.out, d7)),
            "dst_out_sum_2d": _total(dst.out, d2, currency),
            "dst_seconds_since_activity": math.nan
            if dst.last_seen is None
            else now - dst.last_seen,
            "dst_is_new": float(dst.last_seen is None),
        }
        values.update(self._graph_features(source, destination, src, dst, now))
        return {name: float(value) for name, value in values.items()}

    def _graph_features(
        self, source: str, destination: str, src: _Account, dst: _Account, now: int
    ) -> dict[str, float]:
        d2, d7, d30 = now - 2 * DAY, now - CYCLE_WINDOW, now - MAX_WINDOW
        pair = sum(1 for e in src.out if e[1] == destination and e[0] >= d30)
        reverse = sum(1 for e in dst.out if e[1] == source and e[0] >= d30)
        src_neighbours = _parties(src.out, d30) | _parties(src.inn, d30)
        dst_neighbours = _parties(dst.out, d30) | _parties(dst.inn, d30)

        # Directed paths from the destination back to the source: would this transfer close a loop?
        first = _parties(dst.out, d7) - {source, destination}
        into_source = _parties(src.inn, d7) - {source, destination}
        two_hop = len(first & into_source)
        three_hop = 0
        for node in sorted(first)[:FANOUT_CAP]:
            for nxt in sorted(self._neighbours(node, now, "out"))[:FANOUT_CAP]:
                if nxt not in (source, destination, node) and nxt in into_source:
                    three_hop += 1

        # Accounts two steps upstream of the source.
        upstream: set[str] = set()
        for sender in sorted(into_source)[:FANOUT_CAP]:
            upstream |= self._neighbours(sender, now, "inn")
        upstream -= {source, destination}

        # Largest number of the destination's recent senders (plus this one) fed by one account.
        senders = sorted((_parties(dst.inn, d7) | {source}) - {destination})[:FANOUT_CAP]
        fed_by: defaultdict[str, int] = defaultdict(int)
        for sender in senders:
            for origin in self._neighbours(sender, now, "inn"):
                if origin != destination:
                    fed_by[origin] += 1

        return {
            "src_unique_out_30d": len(_parties(src.out, d30)),
            "src_unique_in_2d": len(_parties(src.inn, d2)),
            "src_unique_in_7d": len(_parties(src.inn, d7)),
            "dst_unique_in_2d": len(_parties(dst.inn, d2)),
            "dst_unique_in_7d": len(_parties(dst.inn, d7)),
            "dst_unique_out_30d": len(_parties(dst.out, d30)),
            "pair_count_30d": pair,
            "is_new_pair": float(pair == 0),
            "reverse_pair_count_30d": reverse,
            "common_neighbours_30d": len((src_neighbours & dst_neighbours) - {source, destination}),
            "paths_dst_to_src_2hop_7d": two_hop,
            "paths_dst_to_src_3hop_7d": three_hop,
            "src_upstream_accounts_7d": len(upstream),
            "dst_shared_upstream_7d": max(fed_by.values(), default=0),
        }

    def update(self, tx: Transaction) -> bool:
        """Add ``tx`` to history. Returns False (and changes nothing) for a repeated ID."""
        if tx.transaction_id in self._applied:
            return False
        now = epoch_seconds(tx.timestamp)
        if now < self._clock:
            raise ValueError("events must be processed in non-decreasing timestamp order")
        self._clock = now
        self._applied.add(tx.transaction_id)
        self._applied_order.append((now, tx.transaction_id))
        while self._applied_order[0][0] < now - MAX_WINDOW:
            self._applied.discard(self._applied_order.popleft()[1])
        source = self._accounts[tx.source_account]
        destination = self._accounts[tx.destination_account]
        source.out.append((now, tx.destination_account, tx.amount_minor, tx.currency))
        destination.inn.append((now, tx.source_account, tx.amount_minor, tx.currency))
        source.last_seen = destination.last_seen = now
        return True

    def score_batch(self, batch: list[Transaction]) -> list[dict[str, float]]:
        """Features for one timestamp's events from the preceding state, then update."""
        if len({tx.timestamp for tx in batch}) > 1:
            raise ValueError("a batch must share one timestamp")
        rows = [self.features(tx) for tx in batch]
        for tx in batch:
            self.update(tx)
        return rows


def iter_batches(transactions: pd.DataFrame) -> Iterable[list[Transaction]]:
    batch: list[Transaction] = []
    for row in transactions.itertuples(index=False):
        tx = Transaction(*row)
        if batch and tx.timestamp != batch[0].timestamp:
            yield batch
            batch = []
        batch.append(tx)
    if batch:
        yield batch


def build_features(
    transactions: pd.DataFrame, max_events: int = MAX_EVENTS_PER_ACCOUNT
) -> pd.DataFrame:
    """Feature table for every transaction, computed causally in event-time order."""
    ordered = validate_transactions(transactions)
    state = HistoryState(max_events)
    rows: list[dict] = []
    for batch in iter_batches(ordered):
        for tx, values in zip(batch, state.score_batch(batch), strict=True):
            rows.append({"transaction_id": tx.transaction_id, "as_of": tx.timestamp, **values})
    columns = ["transaction_id", "as_of", *TABULAR_FEATURES, *GRAPH_FEATURES, CURRENCY_FEATURE]
    return pd.DataFrame(rows, columns=columns)
