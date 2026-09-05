import numpy as np
import pandas as pd
import pytest

from transaction_risk import monitoring, pipeline


def test_psi_is_zero_for_the_same_data_and_grows_with_a_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5000)
    assert monitoring.population_stability(reference, reference) == pytest.approx(0)
    small = monitoring.population_stability(reference, reference + 0.1)
    large = monitoring.population_stability(reference, reference + 1.5)
    assert small < monitoring.PSI_MODERATE < monitoring.PSI_LARGE < large


def test_missing_values_and_new_categories_count_as_shifts():
    reference = np.array([1.0, 2.0, 3.0, 4.0] * 50)
    current = np.where(np.arange(200) % 2 == 0, np.nan, reference)
    assert monitoring.population_stability(reference, current) > monitoring.PSI_LARGE
    before = pd.Series(["a"] * 100)
    after = pd.Series(["a"] * 50 + ["b"] * 50)
    assert monitoring.categorical_stability(before, after) > monitoring.PSI_LARGE


def test_report_compares_later_periods_with_an_earlier_reference(run_dir, tmp_path):
    result = monitoring.write_report(run_dir, tmp_path)
    bounds = pipeline.load_bounds(run_dir)
    assert pd.Timestamp(result["reference"]["to_exclusive"]) == bounds["train"][1]
    assert all(pd.Timestamp(w["from"]) >= bounds["train"][1] for w in result["windows"])
    assert result["windows"]
    text = (tmp_path / "monitoring.md").read_text(encoding="utf-8")
    assert "not evidence that accuracy has changed" in text


def test_monitoring_does_not_read_labels(run_dir, tmp_path):
    import shutil

    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    before = monitoring.monitor(copy)
    outcomes = pd.read_csv(copy / "outcomes.csv")
    outcomes["is_suspicious"] = 1 - outcomes["is_suspicious"]
    outcomes.to_csv(copy / "outcomes.csv", index=False)
    assert monitoring.monitor(copy) == before
