"""Split boundaries, label availability, and model persistence."""

import numpy as np
import pandas as pd

from transaction_risk import pipeline
from transaction_risk.evaluation.splits import usable_labels
from transaction_risk.features import GRAPH_FEATURES, TABULAR_FEATURES, build_features
from transaction_risk.models.baselines import RiskModel


def table_for(data, config):
    return pipeline.modelling_table(build_features(data[0]), data[1], config)


def test_splits_are_chronological_and_disjoint(data, small_config):
    table = table_for(data, small_config)
    order = ["warmup", "train", "calibration", "threshold", "test"]
    assert set(table["split"]) == set(order)
    edges = table.groupby("split")["as_of"].agg(["min", "max"]).loc[order]
    for earlier, later in zip(order, order[1:], strict=False):
        assert edges.loc[earlier, "max"] < edges.loc[later, "min"]


def test_labels_not_yet_available_are_excluded(data, small_config):
    table = table_for(data, small_config)
    start = pipeline.data_start(small_config)
    masks = usable_labels(table, small_config.split, start)
    bounds = small_config.split.boundaries(start)
    assert (table.loc[masks["train"], "label_available_at"] <= bounds["train"][1]).all()
    for step in ("calibration", "threshold"):
        assert (table.loc[masks[step], "label_available_at"] <= bounds["test"][0]).all()
        assert (table.loc[masks[step], "split"] == step).all()
    assert masks["train"].sum() < (table["split"] == "train").sum()


def test_unavailable_and_test_labels_cannot_change_models(data, small_config):
    table = table_for(data, small_config)
    masks = usable_labels(table, small_config.split, pipeline.data_start(small_config))
    usable = masks["train"] | masks["calibration"] | masks["threshold"]
    flipped = table.copy()
    flipped.loc[~usable, "is_suspicious"] = 1 - flipped.loc[~usable, "is_suspicious"]
    assert (~usable).sum() > 0

    models, selection = pipeline.fit_models(table, small_config)
    other, other_selection = pipeline.fit_models(flipped, small_config)
    assert selection["operating_points"] == other_selection["operating_points"]
    for name in models:  # noqa: B007 - used by the query strings
        np.testing.assert_array_equal(
            pipeline.predict(models, table).query("model == @name")["calibrated_probability"],
            pipeline.predict(other, table).query("model == @name")["calibrated_probability"],
        )


def test_feature_sets_contain_no_identifiers_or_labels(models):
    banned = ("id", "label", "suspicious", "pattern", "episode", "account")
    for name in (*TABULAR_FEATURES, *GRAPH_FEATURES):
        assert not any(word in name.split("_") for word in banned)
    assert models["tabular"].feature_names == TABULAR_FEATURES
    assert models["graph"].feature_names == TABULAR_FEATURES + GRAPH_FEATURES


def test_reloaded_model_reproduces_saved_predictions(run_dir, tmp_path):
    features = pd.read_csv(run_dir / "features.csv").set_index("transaction_id")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    for name, model in pipeline.load_models(run_dir).items():
        saved = predictions[predictions["model"] == name]
        rows = features.loc[saved["transaction_id"]]
        probability = model.calibrated(model.raw_scores(rows))
        np.testing.assert_allclose(probability, saved["calibrated_probability"], rtol=1e-9)
        model.save(tmp_path / "copy.joblib")
        again = RiskModel.load(tmp_path / "copy.joblib")
        np.testing.assert_array_equal(again.raw_scores(rows), model.raw_scores(rows))
