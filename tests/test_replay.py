"""As-of behaviour of alerts, networks and evidence."""

import json

import pandas as pd

from transaction_risk import pipeline
from transaction_risk.replay import snapshot


def load(run_dir):
    return (
        pd.read_csv(run_dir / "features.csv"),
        pd.read_csv(run_dir / "predictions.csv"),
        pipeline.read_json(run_dir / "selection.json"),
    )


def test_alert_queue_and_network_respect_the_cutoff(run_dir, data):
    transactions = data[0]
    _, predictions, selection = load(run_dir)
    threshold = selection["operating_points"]["graph"]["capacity"]
    everything = snapshot.alert_queue(
        transactions, predictions, "graph", threshold, transactions["timestamp"].max()
    )
    assert len(everything) > 1
    cutoff = everything["timestamp"].sort_values().iloc[len(everything) // 2]
    earlier = snapshot.alert_queue(transactions, predictions, "graph", threshold, cutoff)
    assert 0 < len(earlier) < len(everything)
    assert (earlier["timestamp"] <= cutoff).all()
    account = earlier["source_account"].iloc[0]
    edges = snapshot.neighbourhood(transactions, [account], cutoff, lookback_days=30, hops=2)
    assert not edges.empty
    assert (edges["timestamp"] <= cutoff).all()


def test_evidence_uses_only_earlier_activity_and_no_labels(run_dir, data):
    transactions = data[0]
    features, predictions, selection = load(run_dir)
    threshold = selection["operating_points"]["graph"]["capacity"]
    queue = snapshot.alert_queue(
        transactions, predictions, "graph", threshold, transactions["timestamp"].max()
    )
    chosen = queue["transaction_id"].iloc[0]
    bundle = snapshot.evidence_bundle(
        transactions, features, predictions, "graph", threshold, chosen
    )
    moment = pd.Timestamp(bundle["as_of"])
    linked = [e for events in bundle["earlier_activity"].values() for e in events]
    assert linked
    assert all(pd.Timestamp(e["timestamp"]) < moment for e in linked)
    text = json.dumps(bundle)
    for word in ("is_suspicious", "label_available_at", "episode_id", "gather_scatter"):
        assert word not in text
    assert bundle["score"]["is_alert"] is True

    # Removing everything after the alert leaves the evidence unchanged.
    truncated = transactions[transactions["timestamp"] <= moment]
    again = snapshot.evidence_bundle(truncated, features, predictions, "graph", threshold, chosen)
    assert again["content_sha256"] == bundle["content_sha256"]
    alert = snapshot.build_alert(bundle)
    assert alert.transaction_ids == (chosen,)
    assert alert.evidence_refs
