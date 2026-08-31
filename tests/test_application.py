"""End to end: artefacts, command line and application start."""

import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

from transaction_risk import cli, pipeline

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_run_is_complete_and_reported_metrics_match_predictions(run_dir):
    assert pipeline.is_complete(run_dir)
    saved = pipeline.read_json(run_dir / "metrics.json")
    for name, entry in saved["models"].items():
        part = pipeline.scored_test_rows(run_dir, name)
        from sklearn.metrics import average_precision_score

        expected = average_precision_score(part["label"], part["score"])
        assert entry["test"]["average_precision"] == expected


def test_outputs_from_other_data_are_not_reused(run_dir, small_config, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    assert pipeline.is_complete(copy)
    with (copy / "transactions.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert not pipeline.is_complete(copy)
    pipeline.generate_data(small_config, copy)
    assert not (copy / "predictions.csv").exists()
    assert not (copy / "model_graph.joblib").exists()


def test_replay_command_scores_with_the_saved_model(run_dir, capsys):
    code = cli.main(["replay", "--run-dir", str(run_dir), "--as-of", "2025-01-28T00:00"])
    assert code == 0
    assert "events scored up to" in capsys.readouterr().out


def test_demo_command_reuses_prepared_artefacts(run_dir, capsys):
    before = (run_dir / "model_graph.joblib").stat().st_mtime_ns
    assert cli.main(["demo", "--no-serve", "--run-dir", str(run_dir)]) == 0
    assert "using existing artefacts" in capsys.readouterr().out
    assert (run_dir / "model_graph.joblib").stat().st_mtime_ns == before


def test_application_renders_and_replay_controls_work(run_dir, monkeypatch):
    monkeypatch.setenv("TRANSACTION_RISK_RUN_DIR", str(run_dir))
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Overview", "Replay", "Investigation", "Experiments"]

    def held_out_count():
        return next(m.value for m in app.metric if m.label == "Held-out events replayed")

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    def replayed():
        return int(held_out_count().split(" of ")[0].replace(",", ""))

    click("Reset to start of period")
    assert replayed() == 1
    click("+ 1 event")
    assert replayed() == 2
    click("+ 1 day")
    assert replayed() > 2
    click("- 1 day")
    click("- 1 event")
    assert replayed() == 1


def test_analyst_note_is_saved_and_shown(run_dir, monkeypatch, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    monkeypatch.setenv("TRANSACTION_RISK_RUN_DIR", str(copy))
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(t for t in app.text_area if t.label == "Note").set_value("look at the sender")
    next(b for b in app.button if b.label == "Save note").click().run()
    assert not app.exception
    assert any("look at the sender" in t.value for t in app.text)


def test_application_explains_a_missing_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSACTION_RISK_RUN_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert "No trained run" in app.warning[0].value
