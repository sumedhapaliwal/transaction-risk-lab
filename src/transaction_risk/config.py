"""Experiment configuration loaded from TOML."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .data.generator import GeneratorConfig
from .data.ibm import IngestConfig
from .evaluation.splits import FractionSplit, SplitConfig
from .features.history import MAX_EVENTS_PER_ACCOUNT
from .models.baselines import CANDIDATES


@dataclass(frozen=True)
class EvaluationConfig:
    alerts_per_day: int = 15
    top_k: tuple[int, ...] = (5, 10, 15, 30)
    bootstrap_resamples: int = 500
    latency_events: int = 500
    # Length of the review period used for top-K budgets and bootstrap blocks.
    period_hours: int = 24


@dataclass(frozen=True)
class ModelConfig:
    candidates: int = 1
    history_max_events: int = MAX_EVENTS_PER_ACCOUNT

    def __post_init__(self) -> None:
        if not 1 <= self.candidates <= len(CANDIDATES):
            raise ValueError(f"models.candidates must be between 1 and {len(CANDIDATES)}")


@dataclass(frozen=True)
class ExperimentConfig:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    # Set for imported data; the generator and day-based split are then unused.
    ingest: IngestConfig | None = None
    fractions: FractionSplit | None = None

    def __post_init__(self) -> None:
        if (self.ingest is None) != (self.fractions is None):
            raise ValueError("imported data needs both [ingest] and [fractions]")
        if self.ingest is None and self.split.end_day != self.generator.days:
            raise ValueError("split.end_day must equal generator.days")

    @property
    def seed(self) -> int:
        return self.ingest.seed if self.ingest else self.generator.seed

    def to_dict(self) -> dict:
        out = asdict(self)
        unused = ("generator", "split") if self.ingest else ("ingest", "fractions")
        for key in unused:
            del out[key]
        return out

    @staticmethod
    def from_dict(raw: dict) -> ExperimentConfig:
        evaluation = dict(raw.get("evaluation", {}))
        if "top_k" in evaluation:
            evaluation["top_k"] = tuple(evaluation["top_k"])
        return ExperimentConfig(
            generator=GeneratorConfig(**raw.get("generator", {})),
            split=SplitConfig(**raw.get("split", {})),
            evaluation=EvaluationConfig(**evaluation),
            models=ModelConfig(**raw.get("models", {})),
            ingest=IngestConfig(**raw["ingest"]) if "ingest" in raw else None,
            fractions=FractionSplit(**raw["fractions"]) if "fractions" in raw else None,
        )

    @staticmethod
    def load(path: Path | None = None) -> ExperimentConfig:
        if path is None:
            return ExperimentConfig()
        return ExperimentConfig.from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))
