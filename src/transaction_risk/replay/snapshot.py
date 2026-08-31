"""As-of views over a run: alert queue, account relationships, timeline and evidence export.

Every function takes an explicit cutoff. None of them reads outcome labels, so nothing learned
after the cutoff can appear in an alert's evidence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import pandas as pd

from ..data.contracts import Alert, Transaction, minor_units
from ..features.history import (
    CURRENCY_FEATURE,
    FEATURE_SCHEMA_VERSION,
    GRAPH_FEATURES,
    MAX_EVENTS_PER_ACCOUNT,
    TABULAR_FEATURES,
    HistoryState,
    iter_batches,
)
from ..models.baselines import RiskModel

EVIDENCE_LOOKBACK_DAYS = 30
EVIDENCE_EVENTS_PER_ACCOUNT = 50


def amounts(rows: pd.DataFrame) -> pd.Series:
    """Amounts in whole units of each row's own currency."""
    return rows["amount_minor"] / rows["currency"].map(minor_units).astype("int64")


def visible(transactions: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Transactions that had happened at ``as_of`` (inclusive)."""
    return transactions[transactions["timestamp"] <= as_of]


def history_for_alert(transactions: pd.DataFrame, transaction_id: str) -> pd.DataFrame:
    """The alerted event plus everything strictly earlier: what existed when it was scored.

    Other events with the same timestamp are excluded, matching how features are computed.
    """
    match = transactions[transactions["transaction_id"] == transaction_id]
    if match.empty:
        raise KeyError(f"unknown transaction {transaction_id}")
    moment = match["timestamp"].iloc[0]
    keep = (transactions["timestamp"] < moment) | (transactions["transaction_id"] == transaction_id)
    return transactions[keep]


def alert_queue(
    transactions: pd.DataFrame,
    predictions: pd.DataFrame,
    model: str,
    threshold: float,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Held-out-period events scoring at or above ``threshold`` that existed at ``as_of``."""
    rows = predictions[
        (predictions["model"] == model)
        & (predictions["split"] == "test")
        & (predictions["calibrated_probability"] >= threshold)
    ]
    queue = rows.merge(visible(transactions, as_of), on="transaction_id", validate="one_to_one")
    queue["alert_id"] = "AL-" + model + "-" + queue["transaction_id"]
    queue["review_state"] = "unreviewed"
    return queue.sort_values(
        ["calibrated_probability", "timestamp", "transaction_id"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def neighbourhood(
    events: pd.DataFrame,
    accounts: list[str],
    as_of: pd.Timestamp,
    lookback_days: int = 7,
    hops: int = 1,
    max_edges: int = 80,
) -> pd.DataFrame:
    """Transfers within ``hops`` of the given accounts, inside the look-back window.

    When more than ``max_edges`` qualify, the nearest and then most recent are kept.
    """
    window = events[
        (events["timestamp"] <= as_of)
        & (events["timestamp"] >= as_of - pd.Timedelta(days=lookback_days))
    ]
    frontier = set(accounts)
    seen_accounts = set(accounts)
    picked: list[pd.DataFrame] = []
    taken: set[str] = set()
    for hop in range(hops):
        touching = window[
            (window["source_account"].isin(frontier) | window["destination_account"].isin(frontier))
            & ~window["transaction_id"].isin(taken)
        ]
        picked.append(
            touching.assign(hop=hop + 1).sort_values(
                ["timestamp", "transaction_id"], ascending=False
            )
        )
        taken |= set(touching["transaction_id"])
        parties = set(touching["source_account"]) | set(touching["destination_account"])
        frontier = parties - seen_accounts
        seen_accounts |= parties
    if not picked:
        return window.iloc[0:0].assign(hop=0)
    return pd.concat(picked).head(max_edges).reset_index(drop=True)


def account_timeline(events: pd.DataFrame, account: str, as_of: pd.Timestamp) -> pd.DataFrame:
    rows = events[
        ((events["source_account"] == account) | (events["destination_account"] == account))
        & (events["timestamp"] <= as_of)
    ].copy()
    outgoing = rows["source_account"] == account
    rows["direction"] = outgoing.map({True: "out", False: "in"})
    rows["counterparty"] = rows["destination_account"].where(outgoing, rows["source_account"])
    rows["amount"] = amounts(rows)
    rows["signed_amount"] = rows["amount"].where(~outgoing, -rows["amount"])
    return rows.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)


def observations(values: dict) -> list[str]:
    """Plain statements about the history at scoring time.

    These are supporting observations for an analyst. They are not the model's reasons for the
    score and not evidence of wrongdoing.
    """
    notes: list[str] = []

    def count(name: str) -> int:
        return int(values.get(name) or 0)

    if count("is_new_pair"):
        notes.append("No earlier transfer from this source to this destination in 30 days.")
    if count("reverse_pair_count_30d"):
        notes.append(
            f"The destination sent to the source {count('reverse_pair_count_30d')} time(s) "
            "in the previous 30 days."
        )
    loops = count("paths_dst_to_src_2hop_7d") + count("paths_dst_to_src_3hop_7d")
    if loops:
        notes.append(f"{loops} short path(s) led from the destination back to the source (7 days).")
    if count("src_unique_in_2d") >= 2:
        notes.append(
            f"The source received money from {count('src_unique_in_2d')} accounts in the "
            "previous 48 hours."
        )
    if count("dst_unique_in_2d") >= 2:
        notes.append(
            f"The destination received money from {count('dst_unique_in_2d')} accounts in the "
            "previous 48 hours."
        )
    if count("dst_shared_upstream_7d") >= 2:
        notes.append(
            f"{count('dst_shared_upstream_7d')} of the destination's senders were recently funded "
            "by the same account."
        )
    if values.get("src_inflow_to_amount_2d", 0) >= 0.8:
        notes.append(
            f"The source's 48-hour inflow was {values['src_inflow_to_amount_2d']:.1f} times "
            "this amount."
        )
    if count("src_is_new"):
        notes.append("The source account had no earlier activity.")
    if count("dst_is_new"):
        notes.append("The destination account had no earlier activity.")
    return notes


def evidence_bundle(
    transactions: pd.DataFrame,
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    model: str,
    threshold: float,
    transaction_id: str,
) -> dict:
    """Reproducible, label-free record of what was available when an event was scored."""
    history = history_for_alert(transactions, transaction_id)
    event = history[history["transaction_id"] == transaction_id].iloc[0]
    moment = event["timestamp"]
    accounts = [event["source_account"], event["destination_account"]]
    earlier = history[
        (history["timestamp"] < moment)
        & (history["timestamp"] >= moment - pd.Timedelta(days=EVIDENCE_LOOKBACK_DAYS))
    ]
    related: dict[str, list[dict]] = {}
    for account in accounts:
        rows = account_timeline(earlier, account, moment).tail(EVIDENCE_EVENTS_PER_ACCOUNT)
        related[account] = [_record(r) for r in rows.to_dict("records")]

    scored = predictions[
        (predictions["model"] == model) & (predictions["transaction_id"] == transaction_id)
    ]
    if scored.empty:
        raise KeyError(f"no saved {model} prediction for {transaction_id}")
    prediction = scored.iloc[0]
    row = features[features["transaction_id"] == transaction_id].iloc[0]
    values = {
        name: (None if pd.isna(row[name]) else float(row[name]))
        for name in (*TABULAR_FEATURES, *GRAPH_FEATURES, CURRENCY_FEATURE)
    }
    probability = float(prediction["calibrated_probability"])
    bundle = {
        "alert_id": f"AL-{model}-{transaction_id}",
        "as_of": moment.isoformat(),
        "data_mode": f"synthetic data ({event['dataset_id']})",
        "transaction": _record(event.to_dict()),
        "score": {
            "model": model,
            "model_version": str(prediction["model_version"]),
            "raw_score": float(prediction["raw_score"]),
            "calibrated_probability": probability,
            "alert_threshold": float(threshold),
            "is_alert": probability >= threshold,
        },
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "features": values,
        "observations": observations({k: v for k, v in values.items() if v is not None}),
        "earlier_activity": related,
        "note": "Observations support review; they do not establish wrongdoing or explain the "
        "model causally.",
    }
    bundle["content_sha256"] = hashlib.sha256(
        json.dumps(bundle, sort_keys=True).encode()
    ).hexdigest()
    return bundle


def _record(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if isinstance(value, pd.Timestamp):
            value = value.isoformat()
        elif hasattr(value, "item"):
            value = value.item()
        out[key] = value
    return out


def build_alert(bundle: dict) -> Alert:
    refs = tuple(
        e["transaction_id"] for events in bundle["earlier_activity"].values() for e in events
    )
    return Alert(
        alert_id=bundle["alert_id"],
        transaction_ids=(bundle["transaction"]["transaction_id"],),
        queued_at=pd.Timestamp(bundle["as_of"]),
        evidence_refs=tuple(dict.fromkeys(refs)),
        score=bundle["score"]["calibrated_probability"],
    )


def stream_scores(
    transactions: pd.DataFrame,
    model: RiskModel,
    as_of: pd.Timestamp,
    score_from: pd.Timestamp,
    on_batch: Callable[[list[Transaction], list[float]], None] | None = None,
    max_events: int = MAX_EVENTS_PER_ACCOUNT,
) -> pd.DataFrame:
    """Replay events through the history state one timestamp at a time and score them.

    Events before ``score_from`` only build history. Events after ``as_of`` are never read.
    """
    state = HistoryState(max_events)
    ids: list[str] = []
    rows: list[dict] = []
    stamps: list[pd.Timestamp] = []
    for batch in iter_batches(visible(transactions, as_of)):
        values = state.score_batch(batch)
        if batch[0].timestamp < score_from:
            continue
        ids += [tx.transaction_id for tx in batch]
        stamps += [tx.timestamp for tx in batch]
        rows += values
        if on_batch is not None:
            raw = model.raw_scores(pd.DataFrame(values))
            on_batch(batch, list(model.calibrated(raw)))
    if not rows:
        return pd.DataFrame(columns=["transaction_id", "timestamp", "calibrated_probability"])
    raw = model.raw_scores(pd.DataFrame(rows))
    return pd.DataFrame(
        {
            "transaction_id": ids,
            "timestamp": stamps,
            "raw_score": raw,
            "calibrated_probability": model.calibrated(raw),
        }
    )
