"""Label availability in the delayed-label experiments, on a small generated dataset."""

from dataclasses import asdict

import pandas as pd

from transaction_risk.evaluation import delayed

SHORT = delayed.MatrixConfig(seeds=(11,), label_delays_days=(0, 3), temporal=False)


def run(small_config, matrix=SHORT):
    generator = asdict(small_config.generator)
    return delayed.run_seed(11, matrix, generator, small_config.split, log=lambda _: None)


def test_longer_delay_leaves_fewer_labels_and_every_cell_is_reported(small_config):
    result = run(small_config)
    cells = {(r["model"], r["schedule"], r["delay_days"]): r for r in result["runs"]}
    assert len(cells) == 2 * 3 * 2
    for model in ("tabular", "graph"):
        now, later = (cells[(model, "train_window", d)] for d in (0, 3))
        assert later["labelled_rows_last_fit"] < now["labelled_rows_last_fit"]
        fixed = cells[(model, "fixed_at_test_start", 3)]
        periodic = cells[(model, "periodic_refit", 3)]
        assert periodic["labelled_rows_last_fit"] > fixed["labelled_rows_last_fit"]
        assert periodic["fits"] > 1
    censoring = {c["delay_days"]: c for c in result["censoring"]}
    assert censoring[0]["train_rows_not_yet_labelled_at_fit"] == 0
    assert censoring[3]["train_rows_not_yet_labelled_at_fit"] > 0
    assert censoring[3]["test_rows_unlabelled_at_end_of_data"] > 0


def test_no_fit_sees_a_label_before_it_is_available(small_config, monkeypatch):
    latest = []
    real = delayed.train_model

    def spy(name, rows, labels, seed):
        latest.append(rows["label_available_at"].max())
        return real(name, rows, labels, seed)

    monkeypatch.setattr(delayed, "train_model", spy)
    run(small_config, delayed.MatrixConfig(seeds=(11,), label_delays_days=(3,), temporal=False))
    bounds = small_config.split.boundaries(pd.Timestamp(small_config.generator.start, tz="UTC"))
    train_end, test_start = bounds["train"][1], bounds["test"][0]
    # Per model: train window, fixed at test start, then one fit per three-day refit.
    decision_times = [train_end, test_start, test_start, test_start + pd.Timedelta(days=3)] * 2
    assert len(latest) == len(decision_times)
    for available, decided in zip(latest, decision_times, strict=True):
        assert available <= decided
    # The second refit uses labels that arrived during the test period.
    assert latest[3] > test_start


def test_summary_and_report(small_config, tmp_path):
    result = run(small_config)
    payload = delayed.write_report([result], SHORT, {"command": "test"}, tmp_path)
    assert len(payload["summary"]) == 12
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "not a sampling confidence interval" in text
