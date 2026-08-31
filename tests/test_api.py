"""HTTP service contract, online scoring, duplicates, restart, reset and annotations."""

import shutil

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from transaction_risk import pipeline
from transaction_risk.api import create_app


@pytest.fixture
def service(run_dir, tmp_path):
    path = tmp_path / "run"
    shutil.copytree(run_dir, path)
    return path


def client_for(path):
    return TestClient(create_app(path))


def payload(row):
    return {
        "transaction_id": row.transaction_id,
        "source_account": row.source_account,
        "destination_account": row.destination_account,
        "timestamp": row.timestamp.isoformat(),
        "amount_minor": int(row.amount_minor),
        "currency": row.currency,
        "payment_type": row.payment_type,
    }


def new_event(number, stamp, **changes):
    return {
        "transaction_id": f"NEW{number}",
        "source_account": "AC-new-a",
        "destination_account": "AC-new-b",
        "timestamp": stamp.isoformat(),
        "amount_minor": 12345,
        "currency": "USD",
        "payment_type": "instant",
    } | changes


def held_out(path, count):
    transactions = pipeline.load_data(path)[0]
    start = pipeline.load_bounds(path)["test"][0]
    return start, transactions[transactions["timestamp"] >= start].head(count)


def probability(result, model):
    return result["scores"][model]["calibrated_probability"]


def test_health_and_run_metadata(service):
    client = client_for(service)
    assert client.get("/health").json()["status"] == "ok"
    metadata = client.get("/run").json()
    assert set(metadata["models"]) >= {"rules", "tabular", "graph"}
    assert metadata["dataset"]["kind"] == "synthetic"


def test_online_scores_equal_saved_predictions_and_survive_restart(service):
    start, rows = held_out(service, 60)
    saved = pd.read_csv(service / "predictions.csv").set_index(["model", "transaction_id"])
    client = client_for(service)
    client.post("/replay/reset", json={"as_of": start.isoformat()})
    events = [payload(r) for r in rows.itertuples()]
    first = client.post("/score", json={"events": events[:30]}).json()["results"]
    restarted = client_for(service)
    assert restarted.get("/session").json()["submitted_events"] == 30
    second = restarted.post("/score", json={"events": events[30:]}).json()["results"]
    for result in first + second:
        for model in ("rules", "tabular", "graph"):
            expected = saved.loc[(model, result["transaction_id"]), "calibrated_probability"]
            np.testing.assert_allclose(probability(result, model), expected, rtol=1e-9)


def test_duplicates_are_idempotent_and_conflicts_refused(service):
    client = client_for(service)
    stamp = pd.Timestamp(client.get("/session").json()["clock"]) + pd.Timedelta(hours=1)
    event = new_event(1, stamp)
    first = client.post("/score", json={"events": [event]}).json()["results"][0]
    again = client.post("/score", json={"events": [event]}).json()["results"][0]
    assert (first["duplicate"], again["duplicate"]) == (False, True)
    assert again["scores"] == first["scores"]
    assert client.get("/session").json()["submitted_events"] == 1
    changed = event | {"amount_minor": 1}
    assert client.post("/score", json={"events": [changed]}).status_code == 409
    older = new_event(2, stamp - pd.Timedelta(minutes=1))
    assert client.post("/score", json={"events": [older]}).status_code == 409
    historical = payload(next(pipeline.load_data(service)[0].tail(1).itertuples()))
    assert client.post("/score", json={"events": [historical]}).status_code == 409
    # A batch with one bad event changes nothing.
    good = new_event(3, stamp + pd.Timedelta(hours=1))
    assert client.post("/score", json={"events": [good, older]}).status_code == 409
    assert client.get("/session").json()["submitted_events"] == 1


def test_same_time_events_do_not_see_each_other_across_requests(service):
    client = client_for(service)
    stamp = pd.Timestamp(client.get("/session").json()["clock"]) + pd.Timedelta(hours=1)
    a = new_event(1, stamp)
    b = new_event(2, stamp)
    one = client.post("/score", json={"events": [a]}).json()["results"][0]
    two = client.post("/score", json={"events": [b]}).json()["results"][0]
    assert one["scores"] == two["scores"]
    later = new_event(3, stamp + pd.Timedelta(minutes=5))
    three = client.post("/score", json={"events": [later]}).json()["results"][0]
    assert three["scores"] != one["scores"]  # both earlier transfers are history now
    client.post("/replay/reset", json={"as_of": stamp.isoformat()})
    assert client.get("/session").json()["submitted_events"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"amount_minor": 0},
        {"amount_minor": 10.5},
        {"currency": "XXX"},
        {"payment_type": "barter"},
        {"source_account": ""},
        {"unexpected": 1},
    ],
)
def test_invalid_events_are_rejected(service, change):
    client = client_for(service)
    stamp = pd.Timestamp("2030-01-01T00:00:00Z")
    response = client.post("/score", json={"events": [new_event(1, stamp, **change)]})
    assert response.status_code == 422


def test_queries_are_bounded(service):
    client = client_for(service)
    start, _ = held_out(service, 1)
    window = {"start": start.isoformat(), "end": (start + pd.Timedelta(days=1)).isoformat()}
    page = client.get("/transactions", params=window | {"limit": 5}).json()
    assert len(page["items"]) == 5
    assert page["total"] > 5
    assert client.get("/transactions", params=window | {"limit": 100000}).status_code == 422
    assert client.get("/transactions", params=window | {"model": "nope"}).status_code == 404


def test_alerts_evidence_and_annotations(service):
    client = client_for(service)
    outcomes_before = (service / "outcomes.csv").read_bytes()
    queue = client.get("/alerts", params={"limit": 3}).json()
    assert queue["items"]
    transaction = queue["items"][0]["transaction_id"]
    by_version = client.get("/alerts", params={"model": queue["model_version"], "limit": 1})
    assert by_version.json()["items"][0]["transaction_id"] == transaction

    export = client.get(f"/alerts/{transaction}/evidence")
    assert "attachment" in export.headers["content-disposition"]
    assert "is_suspicious" not in export.text
    again = client.get(f"/alerts/{transaction}/evidence")
    assert again.json()["content_sha256"] == export.json()["content_sha256"]

    body = {"state": "escalated", "note": "check counterparties"}
    assert client.post(f"/alerts/{transaction}/annotations", json=body).status_code == 201
    detail = client_for(service).get(f"/alerts/{transaction}").json()
    assert [a["state"] for a in detail["annotations"]] == ["escalated"]
    listed = client.get("/alerts", params={"limit": 3}).json()["items"][0]
    assert listed["review_state"] == "escalated"
    assert (service / "outcomes.csv").read_bytes() == outcomes_before
    bad = {"state": "confirmed_fraud"}
    assert client.post(f"/alerts/{transaction}/annotations", json=bad).status_code == 422
    assert client.get("/alerts/unknown-id").status_code == 404


def test_account_history_respects_the_cutoff(service):
    client = client_for(service)
    _, rows = held_out(service, 1)
    account = rows["source_account"].iloc[0]
    cutoff = rows["timestamp"].iloc[0]
    items = client.get(f"/accounts/{account}/history", params={"as_of": cutoff.isoformat()})
    assert all(pd.Timestamp(i["timestamp"]) <= cutoff for i in items.json()["items"])
    assert client.get("/accounts/nobody/history").status_code == 404


def test_concurrent_submissions_are_all_counted_once(service):
    from concurrent.futures import ThreadPoolExecutor

    client = client_for(service)
    stamp = pd.Timestamp(client.get("/session").json()["clock"]) + pd.Timedelta(hours=1)
    events = [new_event(n, stamp) for n in range(24)]
    with ThreadPoolExecutor(8) as pool:
        replies = list(
            pool.map(lambda e: client.post("/score", json={"events": [e]}), events + events)
        )
    assert all(r.status_code == 200 for r in replies)
    assert client.get("/session").json()["submitted_events"] == 24
    assert sum(not r.json()["results"][0]["duplicate"] for r in replies) == 24


def test_notes_for_other_data_are_set_aside(tmp_path):
    from transaction_risk.service.store import Store

    path = tmp_path / "service.sqlite"
    Store(path, "data-one").annotate("AL-graph-TX1", "dismissed", "routine")
    assert Store(path, "data-one").review_states() == {"AL-graph-TX1": "dismissed"}
    assert Store(path, "data-two").review_states() == {}
    assert Store(tmp_path / "service-data-one.sqlite", "data-one").review_states()
