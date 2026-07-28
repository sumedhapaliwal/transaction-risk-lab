"""IBM-format import, on a hand-written file and on synthetic events rewritten in that format.

Neither is IBM data. These tests check the import code, not anything about the IBM dataset.
"""

from pathlib import Path

import pandas as pd
import pytest

from transaction_risk import cli, pipeline
from transaction_risk.config import EvaluationConfig, ExperimentConfig
from transaction_risk.data.contracts import minor_units
from transaction_risk.data.generator import generate
from transaction_risk.data.ibm import (
    CURRENCY_CODES,
    EXPECTED_HEADER,
    PAYMENT_FORMATS,
    IbmImportError,
    IngestConfig,
    read_ibm,
)
from transaction_risk.evaluation.splits import FractionSplit

SAMPLE = Path(__file__).parent / "fixtures" / "ibm_format_sample.csv"


def test_rows_are_mapped_and_rejections_explained():
    result = read_ibm(SAMPLE, IngestConfig(chunk_rows=4))
    frame = result.transactions.set_index("transaction_id")
    assert len(frame) == 7
    second = frame.loc["IBM0000000001"]
    assert second["source_account"] == "010:8000AAA"
    assert second["destination_account"] == "0020:8000BBB"
    assert second["amount_minor"] == 10010
    bitcoin = frame.loc["IBM0000000003"]
    assert (bitcoin["currency"], bitcoin["amount_minor"]) == ("BTC", 50_000_000)
    # The paid side describes the transfer.
    assert (frame.loc["IBM0000000004", "currency"], frame.loc["IBM0000000004", "amount_minor"]) == (
        "USD",
        4599,
    )
    assert result.report["rejected"] == {
        "amount_not_positive_or_unreadable": 1,
        "bad_timestamp": 1,
        "invalid_label": 1,
        "missing_bank_or_account": 1,
        "unknown_currency": 1,
        "unknown_payment_format": 1,
    }
    assert sorted(result.rejected["data_row"]) == [6, 7, 8, 9, 10, 11]
    assert result.report["identical_rows"] == 1
    assert result.report["subset"]["positives"] == 2
    delay = result.outcomes["label_available_at"] - result.transactions["timestamp"]
    assert delay.between(pd.Timedelta(hours=1), pd.Timedelta(hours=12)).all()


def test_identical_rows_can_be_dropped():
    result = read_ibm(SAMPLE, IngestConfig(drop_identical=True, chunk_rows=2))
    assert len(result.transactions) == 6
    assert result.report["rejected"]["identical_repeat"] == 1


def test_window_is_contiguous_and_keeps_tied_timestamps():
    result = read_ibm(SAMPLE, IngestConfig(max_events=2))
    assert len(result.transactions) == 3  # the second and third rows share a minute
    assert result.report["subset"]["last_event"].startswith("2030-01-01T00:01")
    later = read_ibm(SAMPLE, IngestConfig(start="2030-01-02"))
    assert list(later.transactions["transaction_id"]) == ["IBM0000000012"]


def test_import_is_deterministic():
    a, b = read_ibm(SAMPLE, IngestConfig()), read_ibm(SAMPLE, IngestConfig(chunk_rows=3))
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    pd.testing.assert_frame_equal(a.outcomes, b.outcomes)


def test_unexpected_header_is_refused(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("Time,Amount\n1,2\n", encoding="utf-8")
    with pytest.raises(IbmImportError, match="unexpected header"):
        read_ibm(path, IngestConfig())


def test_command_line_explains_a_file_too_small_to_split(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(SystemExit, match="too few distinct timestamps"):
        cli.main(["import-ibm", "--source", str(SAMPLE), "--run-dir", str(run_dir)])
    assert not run_dir.exists()


def write_ibm_format(path, small_config):
    transactions, outcomes, _ = generate(small_config.generator)
    currency = {code: name for name, code in CURRENCY_CODES.items()}
    payment = {code: name for name, code in PAYMENT_FORMATS.items()}
    payment["instant"] = "Cash"
    amounts = [
        f"{m / minor_units(c):.2f}"
        for m, c in zip(transactions["amount_minor"], transactions["currency"], strict=True)
    ]
    columns = [
        transactions["timestamp"].dt.strftime("%Y/%m/%d %H:%M"),
        "001",
        transactions["source_account"],
        "002",
        transactions["destination_account"],
        amounts,
        transactions["currency"].map(currency),
        amounts,
        transactions["currency"].map(currency),
        transactions["payment_type"].map(payment),
        outcomes["is_suspicious"],
    ]
    frame = pd.DataFrame(dict(enumerate(columns)))
    header = [name.removesuffix(".1") for name in EXPECTED_HEADER]
    frame.to_csv(path, index=False, header=header)
    return len(frame)


def test_imported_run_trains_and_evaluates(tmp_path, small_config):
    source = tmp_path / "Format_Test_Trans.csv"
    rows = write_ibm_format(source, small_config)
    config = ExperimentConfig(
        ingest=IngestConfig(max_events=10_000),
        fractions=FractionSplit(),
        evaluation=EvaluationConfig(
            alerts_per_day=10, top_k=(5,), bootstrap_resamples=30, latency_events=20
        ),
    )
    run_dir = tmp_path / "run"
    report = pipeline.import_ibm(config, source, run_dir)
    assert report["subset"]["rows"] == rows
    assert report["source_file"] == source.name
    assert str(tmp_path) not in (run_dir / "import_report.json").read_text(encoding="utf-8")
    pipeline.train(run_dir)
    result = pipeline.evaluate(run_dir)
    assert result["dataset"]["kind"] == "ibm-aml"
    assert set(result["models"]) == {"rules", "tabular", "graph"}
    assert all(not m["test"]["pattern_slices"] for m in result["models"].values())
    assert pipeline.is_complete(run_dir)
    with pytest.raises(SystemExit, match="imported data"):
        cli.main(["demo", "--rebuild", "--no-serve", "--run-dir", str(run_dir)])
