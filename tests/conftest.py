import pytest

from transaction_risk import pipeline
from transaction_risk.config import EvaluationConfig, ExperimentConfig
from transaction_risk.data.generator import GeneratorConfig
from transaction_risk.evaluation.splits import SplitConfig

SMALL = ExperimentConfig(
    generator=GeneratorConfig(
        seed=11,
        days=30,
        people=240,
        merchants=20,
        employers=6,
        billers=5,
        shopping_events=900,
        peer_events=500,
        group_collections=30,
        family_splits=15,
        settle_up_loops=15,
        suspicious_episodes=60,
    ),
    split=SplitConfig(
        warmup_days=3, train_end_day=18, calibration_end_day=21, test_start_day=24, end_day=30
    ),
    evaluation=EvaluationConfig(
        alerts_per_day=10, top_k=(5, 10), bootstrap_resamples=50, latency_events=40
    ),
)


@pytest.fixture(scope="session")
def small_config():
    return SMALL


@pytest.fixture(scope="session")
def run_dir(tmp_path_factory):
    """A small run with real trained models, built once per test session."""
    path = tmp_path_factory.mktemp("run")
    pipeline.generate_data(SMALL, path)
    pipeline.train(path)
    pipeline.evaluate(path)
    return path


@pytest.fixture(scope="session")
def data(run_dir):
    return pipeline.load_data(run_dir)


@pytest.fixture(scope="session")
def models(run_dir):
    return pipeline.load_models(run_dir)
