"""Gradient-boosted tree baselines with validation-only selection and calibration.

The tabular and graph variants use the same estimator and the same predeclared list of
hyperparameter candidates; only the feature set differs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ..features.history import (
    CURRENCY_FEATURE,
    FEATURE_SCHEMA_VERSION,
    GRAPH_FEATURES,
    TABULAR_FEATURES,
)

MODEL_FEATURES: dict[str, tuple[str, ...]] = {
    "tabular": TABULAR_FEATURES,
    "graph": TABULAR_FEATURES + GRAPH_FEATURES,
}
MODEL_NAMES = ("rules", *MODEL_FEATURES)
MODEL_TITLES = {
    "rules": "Fixed rules",
    "tabular": "Boosted trees, tabular features",
    "graph": "Boosted trees, tabular + historical graph features",
    "gnn": "Directed graph neural network",
    "temporal": "Temporal memory model",
}
CATEGORICAL = ("payment_type_code", CURRENCY_FEATURE)

_COMMON = {"l2_regularization": 1.0, "early_stopping": False}
# The first entry is the default. A run tries the first ``candidates`` entries.
CANDIDATES: tuple[dict, ...] = (
    {"max_iter": 250, "learning_rate": 0.04, "max_leaf_nodes": 15, "min_samples_leaf": 40}
    | _COMMON,
    {"max_iter": 150, "learning_rate": 0.03, "max_leaf_nodes": 7, "min_samples_leaf": 80} | _COMMON,
    {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 30}
    | _COMMON,
)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt_fit(raw: np.ndarray, labels: pd.Series) -> LogisticRegression | None:
    """Platt scaling on held-back data. None if only one class is present."""
    if labels.nunique() < 2:
        return None
    calibrator = LogisticRegression(alpha=1e-6)
    calibrator.fit(_logit(raw), labels.to_numpy())
    return calibrator


def platt_predict(calibrator: LogisticRegression | None, raw: np.ndarray) -> np.ndarray | None:
    if calibrator is None:
        return None
    return calibrator.predict_proba(_logit(raw))[:, 1]


@dataclass
class RiskModel:
    name: str
    feature_names: tuple[str, ...]
    estimator: HistGradientBoostingClassifier
    calibrator: LogisticRegression | None
    version: str

    def _matrix(self, features: pd.DataFrame) -> np.ndarray:
        return features.loc[:, list(self.feature_names)].to_numpy(dtype="float64")

    def raw_scores(self, features: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(self._matrix(features))[:, 1]

    def calibrated(self, raw: np.ndarray) -> np.ndarray | None:
        return platt_predict(self.calibrator, raw)

    def calibrate(self, features: pd.DataFrame, labels: pd.Series) -> None:
        self.calibrator = platt_fit(self.raw_scores(features), labels)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path):
        """Load a model written by ``save``. Only load files you produced yourself (pickle)."""
        model = joblib.load(path)
        if not hasattr(model, "raw_scores") or not hasattr(model, "version"):
            raise TypeError(f"{path} does not contain a saved model")
        return model


def train_model(
    name: str, features: pd.DataFrame, labels: pd.Series, seed: int, params: dict | None = None
) -> RiskModel:
    if labels.nunique() < 2:
        raise ValueError(
            "training data needs both classes: check that labels are available before the end of "
            "the train window"
        )
    params = CANDIDATES[0] if params is None else params
    feature_names = MODEL_FEATURES[name]
    if CURRENCY_FEATURE in features and features[CURRENCY_FEATURE].nunique() > 1:
        feature_names = (*feature_names, CURRENCY_FEATURE)
    estimator = HistGradientBoostingClassifier(
        random_state=seed,
        categorical_features=[n in CATEGORICAL for n in feature_names],
        **params,
    )
    estimator.fit(features.loc[:, list(feature_names)].to_numpy(dtype="float64"), labels.to_numpy())
    signature = json.dumps(
        {
            "name": name,
            "schema": FEATURE_SCHEMA_VERSION,
            "features": feature_names,
            "params": params,
            "seed": seed,
            "rows": hashlib.sha256(
                ",".join(features["transaction_id"].astype(str)).encode()
            ).hexdigest(),
        },
        sort_keys=True,
    )
    version = f"{name}-{hashlib.sha256(signature.encode()).hexdigest()[:10]}"
    return RiskModel(name, feature_names, estimator, None, version)
