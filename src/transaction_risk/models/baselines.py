"""Gradient-boosted tree baselines with validation-only calibration.

Both variants use the same estimator and hyperparameters; only the feature set differs. No
hyperparameter search is run.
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

from ..features.history import FEATURE_SCHEMA_VERSION, GRAPH_FEATURES, TABULAR_FEATURES

MODEL_FEATURES: dict[str, tuple[str, ...]] = {
    "tabular": TABULAR_FEATURES,
    "graph": TABULAR_FEATURES + GRAPH_FEATURES,
}
MODEL_TITLES = {
    "tabular": "Boosted trees, tabular features",
    "graph": "Boosted trees, tabular + historical graph features",
}

HYPERPARAMETERS = {
    "max_iter": 250,
    "learning_rate": 0.04,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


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
        if self.calibrator is None:
            return None
        return self.calibrator.predict_proba(_logit(raw))[:, 1]

    def calibrate(self, features: pd.DataFrame, labels: pd.Series) -> None:
        """Platt scaling on held-back data. Left unset if only one class is present."""
        if labels.nunique() < 2:
            self.calibrator = None
            return
        calibrator = LogisticRegression(alpha=1e-6)
        calibrator.fit(_logit(self.raw_scores(features)), labels.to_numpy())
        self.calibrator = calibrator

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> RiskModel:
        """Load a model written by ``save``. Only load files you produced yourself (pickle)."""
        model = joblib.load(path)
        if not isinstance(model, RiskModel):
            raise TypeError(f"{path} does not contain a RiskModel")
        return model


def train_model(name: str, features: pd.DataFrame, labels: pd.Series, seed: int) -> RiskModel:
    if labels.nunique() < 2:
        raise ValueError("training data needs both classes")
    feature_names = MODEL_FEATURES[name]
    estimator = HistGradientBoostingClassifier(
        random_state=seed,
        categorical_features=[n == "payment_type_code" for n in feature_names],
        **HYPERPARAMETERS,
    )
    estimator.fit(features.loc[:, list(feature_names)].to_numpy(dtype="float64"), labels.to_numpy())
    signature = json.dumps(
        {
            "name": name,
            "schema": FEATURE_SCHEMA_VERSION,
            "features": feature_names,
            "params": HYPERPARAMETERS,
            "seed": seed,
            "rows": hashlib.sha256(
                ",".join(features["transaction_id"].astype(str)).encode()
            ).hexdigest(),
        },
        sort_keys=True,
    )
    version = f"{name}-{hashlib.sha256(signature.encode()).hexdigest()[:10]}"
    return RiskModel(name, feature_names, estimator, None, version)
