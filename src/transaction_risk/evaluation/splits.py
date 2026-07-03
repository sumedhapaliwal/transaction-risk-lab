"""Chronological splits and label availability.

In time order:

    warm-up      history only, never fitted or scored
    train        estimator fitting, using labels available by the end of this window
    calibration  model selection and probability calibration
    threshold    operating-point selection
    test         held out; used only for reporting

Selection, calibration and thresholds use labels available by the start of the test window.

Boundaries are given either as day numbers or as shares of the events in time order. Either way
they are resolved to fixed timestamps and saved with the run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

SPLIT_NAMES = ("warmup", "train", "calibration", "threshold", "test")

Bounds = dict[str, tuple[pd.Timestamp, pd.Timestamp]]


def _increasing(values) -> None:
    if any(a >= b for a, b in zip(values, values[1:], strict=False)):
        raise ValueError("split boundaries must be strictly increasing")


def _bounds(edges: list[pd.Timestamp]) -> Bounds:
    """Half-open [from, to) interval for each split."""
    _increasing(edges)
    return {name: (edges[i], edges[i + 1]) for i, name in enumerate(SPLIT_NAMES)}


@dataclass(frozen=True)
class SplitConfig:
    """Boundaries as days counted from the first day of data."""

    warmup_days: int = 7
    train_end_day: int = 54
    calibration_end_day: int = 63
    test_start_day: int = 72
    end_day: int = 90

    def __post_init__(self) -> None:
        _increasing(self._days())

    def _days(self) -> tuple[int, ...]:
        return (
            0,
            self.warmup_days,
            self.train_end_day,
            self.calibration_end_day,
            self.test_start_day,
            self.end_day,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def boundaries(self, start: pd.Timestamp) -> Bounds:
        return _bounds([start + n * pd.Timedelta(days=1) for n in self._days()])


@dataclass(frozen=True)
class FractionSplit:
    """Boundaries at shares of the events in time order, for data of unknown duration."""

    warmup: float = 0.10
    train_end: float = 0.60
    calibration_end: float = 0.70
    test_start: float = 0.80

    def __post_init__(self) -> None:
        _increasing((0.0, self.warmup, self.train_end, self.calibration_end, self.test_start, 1.0))

    def boundaries(self, timestamps: pd.Series) -> Bounds:
        """``timestamps`` must be sorted. Events sharing a timestamp stay in one split."""
        n = len(timestamps)
        shares = (self.warmup, self.train_end, self.calibration_end, self.test_start)
        edges = [timestamps.iloc[0]]
        edges += [timestamps.iloc[min(n - 1, int(share * n))] for share in shares]
        edges.append(timestamps.iloc[-1] + pd.Timedelta(seconds=1))
        if len(set(edges)) != len(edges):
            raise ValueError(
                "too few distinct timestamps to form every split; use a longer or larger subset"
            )
        return _bounds(edges)


def bounds_to_json(bounds: Bounds) -> dict:
    return {name: [lo.isoformat(), hi.isoformat()] for name, (lo, hi) in bounds.items()}


def bounds_from_json(payload: dict) -> Bounds:
    return {
        name: (pd.Timestamp(payload[name][0]), pd.Timestamp(payload[name][1]))
        for name in SPLIT_NAMES
    }


def assign_split(timestamps: pd.Series, bounds: Bounds) -> pd.Series:
    out = pd.Series("outside", index=timestamps.index, dtype="object")
    for name, (lo, hi) in bounds.items():
        out[(timestamps >= lo) & (timestamps < hi)] = name
    return out


def usable_labels(frame: pd.DataFrame, bounds: Bounds) -> dict[str, pd.Series]:
    """Boolean masks of rows whose label may be used for each model-building step.

    ``frame`` needs ``split`` and ``label_available_at`` columns.
    """
    fit_as_of = bounds["train"][1]
    selection_as_of = bounds["test"][0]
    split, available = frame["split"], frame["label_available_at"]
    return {
        "train": (split == "train") & (available <= fit_as_of),
        "calibration": (split == "calibration") & (available <= selection_as_of),
        "threshold": (split == "threshold") & (available <= selection_as_of),
    }
