"""Command line interface: demo, generate, train, evaluate, replay."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_RUN_DIR = Path("artifacts/demo")
DEFAULT_CONFIG = Path("configs/demo.toml")
APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transaction-risk", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
        return sub

    for name, help_text in (
        ("generate", "create the synthetic dataset"),
        ("demo", "prepare any missing artefacts, then start the application"),
    ):
        sub = add(name, help_text)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    demo = commands.choices["demo"]
    demo.add_argument("--rebuild", action="store_true", help="regenerate, retrain and re-evaluate")
    demo.add_argument("--no-serve", action="store_true", help="prepare artefacts only")
    demo.add_argument("--port", type=int, default=8501)

    importer = add("import-ibm", "import a local IBM AML transaction CSV")
    importer.add_argument("--source", type=Path, required=True, help="path to *_Trans.csv")
    importer.add_argument("--config", type=Path, default=Path("configs/ibm.toml"))
    importer.set_defaults(run_dir=Path("artifacts/ibm"))

    add("train", "build features and train the models")
    add("train-gnn", "add the graph neural network to a trained run (needs the graph extra)")
    evaluate = add("evaluate", "compute metrics from saved predictions")
    evaluate.add_argument(
        "--report-dir", type=Path, help="also copy metrics, manifest and a Markdown report here"
    )
    replay = add("replay", "stream events up to a time through a saved model")
    replay.add_argument("--as-of", required=True, help="ISO time, for example 2025-03-20T12:00")
    replay.add_argument("--model", choices=("rules", "tabular", "graph"), default="graph")
    replay.add_argument("--policy", choices=("f1", "capacity"), default="f1")
    replay.add_argument("--limit", type=int, default=10)
    return parser


def _evaluate(run_dir: Path, report_dir: Path | None = None) -> None:
    from . import pipeline, report

    result = pipeline.evaluate(run_dir)
    for name, entry in result["models"].items():
        print(f"{name}: test average precision {entry['test']['average_precision']:.3f}")
    text = report.render(result)
    (run_dir / "report.md").write_text(text, encoding="utf-8", newline="\n")
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.json", "manifest.json", "report.md"):
            shutil.copyfile(run_dir / name, report_dir / name)
        print(f"report written to {report_dir}")


def _replay(args: argparse.Namespace) -> None:
    import pandas as pd

    from . import pipeline
    from .models.baselines import RiskModel
    from .replay.snapshot import stream_scores

    config = pipeline.load_config(args.run_dir)
    transactions, _, _ = pipeline.load_data(args.run_dir)
    model = RiskModel.load(args.run_dir / f"model_{args.model}.joblib")
    threshold = pipeline.read_json(args.run_dir / "selection.json")["operating_points"][args.model][
        args.policy
    ]
    as_of = pd.Timestamp(args.as_of)
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    start = pipeline.load_bounds(args.run_dir)["test"][0]
    if as_of < start:
        print(f"replay covers the held-out period, which starts {start.isoformat()}")
        return
    scores = stream_scores(
        transactions, model, as_of, start, max_events=config.models.history_max_events
    )
    alerts = scores[scores["calibrated_probability"] >= threshold]
    print(
        f"{len(scores)} events scored up to {as_of.isoformat()} by {model.version}; "
        f"{len(alerts)} at or above the {args.policy} threshold {threshold:.4f}"
    )
    top = alerts.sort_values("calibrated_probability", ascending=False).head(args.limit)
    if not top.empty:
        columns = ["transaction_id", "timestamp", "calibrated_probability"]
        print(top[columns].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "2")

    from . import pipeline
    from .config import ExperimentConfig

    def imported() -> None:
        if not args.config.exists():
            raise SystemExit(f"config not found: {args.config}")
        report = pipeline.import_ibm(ExperimentConfig.load(args.config), args.source, args.run_dir)
        subset = report["subset"]
        print(
            f"imported {subset['rows']} of {report['file']['rows']} rows, "
            f"{subset['first_event']} to {subset['last_event']}; prevalence "
            f"{subset['prevalence']:.5f} (file {report['file']['prevalence']:.5f}); "
            f"rejected {sum(report['rejected'].values())}; details in "
            f"{args.run_dir / 'import_report.json'}"
        )

    def configured() -> ExperimentConfig:
        if args.config.exists():
            return ExperimentConfig.load(args.config)
        if args.config != DEFAULT_CONFIG:
            raise SystemExit(f"config not found: {args.config}")
        return ExperimentConfig()

    try:
        if args.command == "import-ibm":
            imported()
        elif args.command == "generate":
            pipeline.generate_data(configured(), args.run_dir)
            print(f"data written to {args.run_dir}")
        elif args.command == "train":
            pipeline.train(args.run_dir)
            print(f"models and predictions written to {args.run_dir}")
        elif args.command == "train-gnn":
            record = pipeline.train_gnn(args.run_dir)
            print(
                f"graph network trained: epoch {record['chosen_epoch']} of "
                f"{record['epochs_run']}, validation average precision "
                f"{record['validation_average_precision']:.3f}"
            )
        elif args.command == "evaluate":
            _evaluate(args.run_dir, args.report_dir)
        elif args.command == "replay":
            _replay(args)
        elif args.command == "demo":
            if args.rebuild or not pipeline.is_complete(args.run_dir):
                record = args.run_dir / "dataset.json"
                if record.exists() and pipeline.read_json(record)["kind"] != "synthetic":
                    raise SystemExit(
                        f"{args.run_dir} holds imported data: run `train` and `evaluate` on it "
                        "rather than `demo --rebuild`"
                    )
                print("preparing demo artefacts: generate, train, evaluate")
                pipeline.generate_data(configured(), args.run_dir)
                pipeline.train(args.run_dir)
                _evaluate(args.run_dir)
            else:
                print(f"using existing artefacts in {args.run_dir} (--rebuild to recreate)")
            if not args.no_serve:
                env = {**os.environ, "TRANSACTION_RISK_RUN_DIR": str(args.run_dir.resolve())}
                command = [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    str(APP),
                    "--server.port",
                    str(args.port),
                    "--server.address",
                    "localhost",
                    "--server.headless",
                    "true",
                    "--browser.gatherUsageStats",
                    "false",
                ]
                return subprocess.call(command, env=env)
    except (FileNotFoundError, ValueError) as error:  # missing files or unusable data
        raise SystemExit(str(error)) from error
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
