"""Raw transfer attributes as numeric arrays, shared by the neural models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.contracts import CURRENCIES, PAYMENT_TYPES, minor_units

ATTRIBUTE_INPUTS = (
    "amount",
    "hour_sin",
    "hour_cos",
    *(f"weekday_{i}" for i in range(7)),
    *(f"payment_{p}" for p in PAYMENT_TYPES),
    *(f"currency_{c}" for c in CURRENCIES),
)


def log_amounts(frame: pd.DataFrame) -> np.ndarray:
    """log(1 + amount) in whole units of each transfer's own currency."""
    units = frame["currency"].map(minor_units).to_numpy(dtype=np.float64)
    return np.log1p(frame["amount_minor"].to_numpy(dtype=np.float64) / units)


def fit_amount_scale(frame: pd.DataFrame, rows) -> tuple[float, float]:
    """Mean and standard deviation of log amounts, from the given (training) rows only."""
    values = log_amounts(frame)[np.asarray(rows)]
    return float(values.mean()), float(values.std()) or 1.0


def attribute_matrix(frame: pd.DataFrame, mean: float, std: float) -> np.ndarray:
    """One row per transfer with the columns named in ``ATTRIBUTE_INPUTS``."""
    n = len(frame)
    every = np.arange(n)
    out = np.zeros((n, len(ATTRIBUTE_INPUTS)), dtype=np.float32)
    angle = 2 * np.pi * frame["timestamp"].dt.hour.to_numpy() / 24
    out[:, 0] = (log_amounts(frame) - mean) / std
    out[:, 1] = np.sin(angle)
    out[:, 2] = np.cos(angle)
    out[every, 3 + frame["timestamp"].dt.day_of_week.to_numpy()] = 1
    out[every, 10 + frame["payment_type"].map(PAYMENT_TYPES.index).to_numpy()] = 1
    currency = frame["currency"].map(CURRENCIES.index).to_numpy()
    out[every, 10 + len(PAYMENT_TYPES) + currency] = 1
    return out
