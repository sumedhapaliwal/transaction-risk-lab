"""A fixed, transparent rule baseline over the same causal features.

The score is the share of rules that fire. The thresholds are written down here, are not fitted to
any data and are not tuned. They were chosen by someone who knows the synthetic generator's
patterns, so on that data the baseline is better informed than a rule set written blind would be.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .baselines import platt_fit, platt_predict

RULES: tuple[tuple[str, str], ...] = (
    ("pass_through", "0.8 <= src_inflow_to_amount_2d <= 1.25"),
    ("fan_in_to_destination", "dst_unique_in_2d >= 3"),
    ("fan_in_to_source", "src_unique_in_2d >= 3"),
    ("returning_path", "paths_dst_to_src_2hop_7d + paths_dst_to_src_3hop_7d >= 1"),
    ("unusual_amount", "amount_to_src_mean >= 3"),
    ("large_to_new_counterparty", "is_new_pair == 1 and amount_to_src_mean >= 1.5"),
)

FEATURES = (
    "src_inflow_to_amount_2d",
    "dst_unique_in_2d",
    "src_unique_in_2d",
    "paths_dst_to_src_2hop_7d",
    "paths_dst_to_src_3hop_7d",
    "amount_to_src_mean",
    "is_new_pair",
)


def fired(features: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per rule. Missing history never fires a rule."""
    f = features
    loops = f["paths_dst_to_src_2hop_7d"] + f["paths_dst_to_src_3hop_7d"]
    ratio = f["amount_to_src_mean"]
    return pd.DataFrame(
        {
            "pass_through": f["src_inflow_to_amount_2d"].between(0.8, 1.25),
            "fan_in_to_destination": f["dst_unique_in_2d"] >= 3,
            "fan_in_to_source": f["src_unique_in_2d"] >= 3,
            "returning_path": loops >= 1,
            "unusual_amount": ratio >= 3,
            "large_to_new_counterparty": (f["is_new_pair"] == 1) & (ratio >= 1.5),
        },
        index=f.index,
    )


@dataclass
class RuleModel:
    """Same interface as ``RiskModel`` so that evaluation and replay treat both alike."""

    name: str
    feature_names: tuple[str, ...]
    calibrator: LogisticRegression | None
    version: str

    @staticmethod
    def create() -> RuleModel:
        digest = hashlib.sha256(json.dumps(RULES).encode()).hexdigest()[:10]
        return RuleModel("rules", FEATURES, None, f"rules-{digest}")

    def raw_scores(self, features: pd.DataFrame) -> np.ndarray:
        return fired(features).to_numpy().mean(axis=1)

    def calibrate(self, features: pd.DataFrame, labels: pd.Series) -> None:
        self.calibrator = platt_fit(self.raw_scores(features), labels)

    def calibrated(self, raw: np.ndarray) -> np.ndarray | None:
        return platt_predict(self.calibrator, raw)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)
