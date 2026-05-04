"""Chronological splits and label availability.

Days are counted from the first day of data:

    warm-up      history only, never fitted or scored
    train        estimator fitting, using labels available by the end of this window
    calibration  probability calibration
    threshold    operating-point selection
    test         held out; used only for reporting

Calibration and threshold selection use labels available by the start of the test window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    warmup_days: int = 7
    train_end_day: int = 54
    calibration_end_day: int = 63
    test_start_day: int = 72
    end_day: int = 90

    def __post_init__(self) -> None:
        days = (
            0,
            self.warmup_days,
            self.train_end_day,
            self.calibration_end_day,
            self.test_start_day,
            self.end_day,
        )
        if any(a >= b for a, b in zip(days, days[1:], strict=False)):
            raise ValueError("split boundaries must be strictly increasing")

    def to_dict(self) -> dict:
        return asdict(self)

    def boundaries(self, start: pd.Timestamp) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
        """Half-open [from, to) interval for each split."""
        day = pd.Timedelta(days=1)
        edges = [
            start + n * day
            for n in (
                0,
                self.warmup_days,
                self.train_end_day,
                self.calibration_end_day,
                self.test_start_day,
                self.end_day,
            )
        ]
        names = ("warmup", "train", "calibration", "threshold", "test")
        return {name: (edges[i], edges[i + 1]) for i, name in enumerate(names)}


def assign_split(timestamps: pd.Series, config: SplitConfig, start: pd.Timestamp) -> pd.Series:
    out = pd.Series("outside", index=timestamps.index, dtype="object")
    for name, (lo, hi) in config.boundaries(start).items():
        out[(timestamps >= lo) & (timestamps < hi)] = name
    return out


def usable_labels(
    frame: pd.DataFrame, config: SplitConfig, start: pd.Timestamp
) -> dict[str, pd.Series]:
    """Boolean masks of rows whose label may be used for each model-building step.

    ``frame`` needs ``split`` and ``label_available_at`` columns.
    """
    bounds = config.boundaries(start)
    fit_as_of = bounds["train"][1]
    selection_as_of = bounds["test"][0]
    split, available = frame["split"], frame["label_available_at"]
    return {
        "train": (split == "train") & (available <= fit_as_of),
        "calibration": (split == "calibration") & (available <= selection_as_of),
        "threshold": (split == "threshold") & (available <= selection_as_of),
    }
