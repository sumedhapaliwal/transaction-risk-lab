"""Experiment configuration loaded from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .data.generator import GeneratorConfig
from .evaluation.splits import SplitConfig


@dataclass(frozen=True)
class EvaluationConfig:
    alerts_per_day: int = 15
    top_k: tuple[int, ...] = (5, 10, 15, 30)
    bootstrap_resamples: int = 500
    latency_events: int = 500


@dataclass(frozen=True)
class ExperimentConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        if self.split.end_day != self.generator.days:
            raise ValueError("split.end_day must equal generator.days")

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def load(path: Path | None = None) -> ExperimentConfig:
        if path is None:
            return ExperimentConfig()
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        evaluation = dict(raw.get("evaluation", {}))
        if "top_k" in evaluation:
            evaluation["top_k"] = tuple(evaluation["top_k"])
        return ExperimentConfig(
            generator=GeneratorConfig(**raw.get("generator", {})),
            split=SplitConfig(**raw.get("split", {})),
            evaluation=EvaluationConfig(**evaluation),
        )
