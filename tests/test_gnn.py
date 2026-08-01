"""A short real training run of the graph network. Skipped without the optional dependencies."""

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from transaction_risk import pipeline  # noqa: E402
from transaction_risk.models import gnn  # noqa: E402

SHORT = {"max_epochs": 2, "batch_size": 128}


@pytest.fixture(scope="module")
def gnn_run(run_dir, tmp_path_factory):
    path = tmp_path_factory.mktemp("gnn") / "run"
    shutil.copytree(run_dir, path)
    pipeline.train_gnn(path, SHORT)
    pipeline.evaluate(path)
    return path


def test_network_is_trained_and_compared_on_the_same_rows(gnn_run):
    metrics = pipeline.read_json(gnn_run / "metrics.json")
    assert list(metrics["models"]) == ["rules", "tabular", "graph", "gnn"]
    predictions = pd.read_csv(gnn_run / "predictions.csv")
    rows = predictions.groupby("model")["transaction_id"].apply(set)
    assert rows["gnn"] == rows["graph"]
    history = pipeline.read_json(gnn_run / "gnn_history.json")["epochs"]
    assert history[-1]["training_loss"] < history[0]["training_loss"]
    assert pipeline.is_complete(gnn_run)


def test_reloaded_checkpoint_reproduces_saved_scores(gnn_run):
    model = gnn.GnnModel.load(gnn_run / "model_gnn.pt")
    index = gnn.EventIndex(pipeline.load_data(gnn_run)[0])
    saved = pd.read_csv(gnn_run / "predictions.csv").query("model == 'gnn'")
    targets = [index.position[t] for t in saved["transaction_id"]]
    probability = model.calibrated(model.score(index, targets))
    np.testing.assert_allclose(probability, saved["calibrated_probability"], rtol=1e-5)


def test_scores_do_not_change_when_later_events_are_removed(gnn_run):
    model = gnn.GnnModel.load(gnn_run / "model_gnn.pt")
    transactions = pipeline.load_data(gnn_run)[0]
    cut = len(transactions) * 3 // 4
    past = transactions[transactions["timestamp"] <= transactions["timestamp"].iloc[cut]]
    targets = list(range(cut - 100, cut))
    full = model.score(gnn.EventIndex(transactions), targets)
    np.testing.assert_allclose(model.score(gnn.EventIndex(past), targets), full, rtol=1e-6)


def test_training_is_unaffected_by_test_labels(run_dir, gnn_run, tmp_path):
    path = tmp_path / "run"
    shutil.copytree(run_dir, path)
    outcomes = pd.read_csv(path / "outcomes.csv")
    bounds = pipeline.load_bounds(path)
    stamps = pd.to_datetime(pd.read_csv(path / "transactions.csv")["timestamp"], utc=True)
    test = stamps >= bounds["test"][0]
    outcomes.loc[test, "is_suspicious"] = 1 - outcomes.loc[test, "is_suspicious"]
    outcomes.to_csv(path / "outcomes.csv", index=False)
    pipeline.train_gnn(path, SHORT)
    before = pd.read_csv(gnn_run / "predictions.csv").query("model == 'gnn'")
    after = pd.read_csv(path / "predictions.csv").query("model == 'gnn'")
    np.testing.assert_allclose(
        after["calibrated_probability"], before["calibrated_probability"], rtol=1e-6
    )
