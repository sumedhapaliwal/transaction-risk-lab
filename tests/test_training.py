"""Split boundaries, label availability, selection and model persistence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from transaction_risk import pipeline
from transaction_risk.config import ModelConfig
from transaction_risk.evaluation.splits import FractionSplit, usable_labels
from transaction_risk.features import GRAPH_FEATURES, TABULAR_FEATURES, build_features
from transaction_risk.models.baselines import RiskModel
from transaction_risk.models.rules import RuleModel, fired


def bounds_for(data, config):
    return pipeline.split_bounds(config, data[0])


def table_for(data, config):
    return pipeline.modelling_table(build_features(data[0]), data[1], bounds_for(data, config))


def test_splits_are_chronological_and_disjoint(data, small_config):
    table = table_for(data, small_config)
    order = ["warmup", "train", "calibration", "threshold", "test"]
    assert set(table["split"]) == set(order)
    edges = table.groupby("split")["as_of"].agg(["min", "max"]).loc[order]
    for earlier, later in zip(order, order[1:], strict=False):
        assert edges.loc[earlier, "max"] < edges.loc[later, "min"]


def test_labels_not_yet_available_are_excluded(data, small_config):
    table = table_for(data, small_config)
    bounds = bounds_for(data, small_config)
    masks = usable_labels(table, bounds)
    assert (table.loc[masks["train"], "label_available_at"] <= bounds["train"][1]).all()
    for step in ("calibration", "threshold"):
        assert (table.loc[masks[step], "label_available_at"] <= bounds["test"][0]).all()
        assert (table.loc[masks[step], "split"] == step).all()
    assert masks["train"].sum() < (table["split"] == "train").sum()


def test_unavailable_and_test_labels_cannot_change_models(data, small_config):
    table = table_for(data, small_config)
    bounds = bounds_for(data, small_config)
    masks = usable_labels(table, bounds)
    usable = masks["train"] | masks["calibration"] | masks["threshold"]
    flipped = table.copy()
    flipped.loc[~usable, "is_suspicious"] = 1 - flipped.loc[~usable, "is_suspicious"]
    assert (~usable).sum() > 0

    models, selection = pipeline.fit_models(table, small_config, bounds)
    other, other_selection = pipeline.fit_models(flipped, small_config, bounds)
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


def test_candidate_is_chosen_on_validation_labels_only(data, small_config):
    config = replace(small_config, models=ModelConfig(candidates=3))
    table = table_for(data, config)
    bounds = bounds_for(data, config)
    flipped = table.copy()
    test_rows = flipped["split"] == "test"
    flipped.loc[test_rows, "is_suspicious"] = 1 - flipped.loc[test_rows, "is_suspicious"]
    _, selection = pipeline.fit_models(table, config, bounds)
    _, other = pipeline.fit_models(flipped, config, bounds)
    assert selection["model_selection"] == other["model_selection"]
    for name in ("tabular", "graph"):
        record = selection["model_selection"][name]
        scores = [t["validation_average_precision"] for t in record["candidates"]]
        assert len(scores) == 3
        assert scores[record["chosen"]] == max(scores)


def test_fraction_split_keeps_equal_timestamps_together():
    stamps = pd.Series(pd.to_datetime([f"2025-01-01T00:{m // 3:02d}" for m in range(60)], utc=True))
    bounds = FractionSplit().boundaries(stamps)
    edges = [lo for lo, _ in bounds.values()]
    assert edges == sorted(edges)
    for lo, hi in bounds.values():
        inside = stamps[(stamps >= lo) & (stamps < hi)]
        assert not inside.empty
    assert sum(((stamps >= lo) & (stamps < hi)).sum() for lo, hi in bounds.values()) == 60
    with pytest.raises(ValueError, match="distinct"):
        FractionSplit().boundaries(stamps.iloc[:4])


def test_rules_fire_on_their_stated_conditions_and_not_on_missing_history():
    quiet = {
        "src_inflow_to_amount_2d": 0.0,
        "dst_unique_in_2d": 0,
        "src_unique_in_2d": 0,
        "paths_dst_to_src_2hop_7d": 0,
        "paths_dst_to_src_3hop_7d": 0,
        "amount_to_src_mean": float("nan"),
        "is_new_pair": 1,
    }
    busy = quiet | {
        "src_inflow_to_amount_2d": 1.0,
        "dst_unique_in_2d": 3,
        "src_unique_in_2d": 4,
        "paths_dst_to_src_3hop_7d": 1,
        "amount_to_src_mean": 3.5,
    }
    frame = pd.DataFrame([quiet, busy])
    assert fired(frame).sum(axis=1).tolist() == [0, 6]
    assert RuleModel.create().raw_scores(frame).tolist() == [0.0, 1.0]
