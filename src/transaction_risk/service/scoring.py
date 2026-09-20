"""Online scoring of submitted events with the saved feature models.

A session starts at a point in time with history built from the run's earlier events. Submitted
events must not be older than the newest one already seen. Events sharing a timestamp are scored
against the same earlier state whatever order or requests they arrive in: they enter history only
when a later event arrives.

Submitting an identical event again returns the first result without counting it twice. Reusing an
ID for different content is refused. Accepted events are stored, so a restarted service rebuilds the
same state.

Submissions are serialised by a lock, so concurrent requests cannot interleave history updates. The
lock is per process: run one service process per run directory.
"""

from __future__ import annotations

import threading

import pandas as pd

from ..data.contracts import Transaction, validate_transactions
from ..features.history import HistoryState, iter_batches
from .store import Store

PAYLOAD_FIELDS = (
    "transaction_id",
    "source_account",
    "destination_account",
    "timestamp",
    "amount_minor",
    "currency",
    "payment_type",
)


class ScoringConflict(ValueError):
    """The submission contradicts what the session has already seen."""


def _payload(tx: Transaction) -> dict:
    values = {name: getattr(tx, name) for name in PAYLOAD_FIELDS}
    values["timestamp"] = tx.timestamp.isoformat()
    values["amount_minor"] = int(tx.amount_minor)
    return values


class ScoringSession:
    def __init__(
        self,
        transactions: pd.DataFrame,
        models: dict,
        thresholds: dict[str, dict],
        store: Store,
        dataset_id: str,
        max_events_per_account: int,
    ):
        self.transactions = transactions
        self.models = models
        self.thresholds = thresholds
        self.store = store
        self.dataset_id = dataset_id
        self.max_events = max_events_per_account
        self._lock = threading.Lock()
        saved = store.session_start()
        if saved is None:
            # By default a session continues from the end of the data.
            start = transactions["timestamp"].iloc[-1] + pd.Timedelta(seconds=1)
            store.reset(start.isoformat())
            saved = start.isoformat()
        self._load(pd.Timestamp(saved), store.submitted())

    def _load(self, start: pd.Timestamp, submitted: list[tuple[dict, dict]]) -> None:
        self.start = start
        self.state = HistoryState(self.max_events)
        earlier = self.transactions[self.transactions["timestamp"] < start]
        for batch in iter_batches(earlier):
            for tx in batch:
                self.state.update(tx)
        self.known = {tx.transaction_id: tx for tx in _as_transactions(earlier)}
        self.pending: list[Transaction] = []
        self.responses: dict[str, tuple[dict, dict]] = {}
        self.clock = start
        for payload, response in submitted:
            tx = self._transaction(payload)
            self._advance(tx.timestamp)
            self.pending.append(tx)
            self.responses[tx.transaction_id] = (payload, response)

    def reset(self, start: pd.Timestamp) -> None:
        with self._lock:
            self.store.reset(start.isoformat())
            self._load(start, [])

    @property
    def status(self) -> dict:
        return {
            "start": self.start.isoformat(),
            "clock": self.clock.isoformat(),
            "history_events": len(self.known),
            "submitted_events": len(self.responses),
        }

    def _transaction(self, values: dict) -> Transaction:
        stamp = pd.Timestamp(values["timestamp"])
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        fields = {name: values[name] for name in PAYLOAD_FIELDS}
        fields["timestamp"] = stamp
        return Transaction(**fields, dataset_id=self.dataset_id)

    def _advance(self, stamp: pd.Timestamp) -> None:
        if stamp > self.clock:
            for tx in self.pending:
                self.state.update(tx)
            self.pending = []
            self.clock = stamp

    def submit(self, events: list[dict]) -> list[dict]:
        """Score a batch. Either every new event in it is accepted or none is."""
        with self._lock:
            return self._submit(events)

    def _submit(self, events: list[dict]) -> list[dict]:
        parsed = [self._transaction(e) for e in events]
        seen: dict[str, Transaction] = {}
        for tx in parsed:
            if seen.setdefault(tx.transaction_id, tx) != tx:
                raise ScoringConflict(
                    f"{tx.transaction_id} appears twice in the batch with other content"
                )
        incoming = _as_transactions(validate_transactions(pd.DataFrame(parsed)))

        fresh: list[Transaction] = []
        repeated: dict[str, dict] = {}
        for tx in incoming:
            payload = _payload(tx)
            if tx.transaction_id in self.responses:
                first, response = self.responses[tx.transaction_id]
                if first != payload:
                    raise ScoringConflict(f"{tx.transaction_id} was submitted with other content")
                repeated[tx.transaction_id] = response | {"duplicate": True}
            elif tx.transaction_id in self.known:
                raise ScoringConflict(f"{tx.transaction_id} is already part of the history")
            else:
                if tx.timestamp < self.clock:
                    raise ScoringConflict(
                        f"{tx.transaction_id} is older than the session clock "
                        f"{self.clock.isoformat()}; reset the session to replay earlier events"
                    )
                fresh.append(tx)

        results: dict[str, dict] = dict(repeated)
        committed = list(self.responses.values())
        records = []
        try:
            for tx in fresh:  # already in time order
                self._advance(tx.timestamp)
                response = self._score(tx)
                payload = _payload(tx)
                self.pending.append(tx)
                self.responses[tx.transaction_id] = (payload, response)
                records.append((tx.transaction_id, payload, response))
                results[tx.transaction_id] = response | {"duplicate": False}
            if records:
                self.store.record(records)
        except BaseException:
            # Nothing from this batch was stored, so none of it may stay in memory either.
            self._load(self.start, committed)
            raise
        return [results[e["transaction_id"]] for e in events]

    def _score(self, tx: Transaction) -> dict:
        row = pd.DataFrame([{"transaction_id": tx.transaction_id, **self.state.features(tx)}])
        scores = {}
        for name, model in self.models.items():
            raw = model.raw_scores(row)
            probability = float(model.calibrated(raw)[0])
            scores[name] = {
                "model_version": model.version,
                "raw_score": float(raw[0]),
                "calibrated_probability": probability,
                "alert": {
                    policy: probability >= threshold
                    for policy, threshold in self.thresholds[name].items()
                },
            }
        return {"transaction_id": tx.transaction_id, "scores": scores}


def _as_transactions(frame: pd.DataFrame) -> list[Transaction]:
    return [Transaction(*row) for row in frame.itertuples(index=False)]
