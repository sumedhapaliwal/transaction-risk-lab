"""Record definitions and validation for transaction data.

Money is stored as integer minor units with an explicit currency. Outcomes (labels) are kept in a
separate table from model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Order is part of the feature schema: append only.
PAYMENT_TYPES = ("ach", "card", "instant", "wire", "cash", "cheque", "bitcoin", "reinvestment")
CURRENCIES = (
    "USD",
    "EUR",
    "BTC",
    "CNY",
    "JPY",
    "INR",
    "RUB",
    "GBP",
    "AUD",
    "CAD",
    "CHF",
    "MXN",
    "ILS",
    "BRL",
    "SAR",
)
# Stored minor units per whole unit of currency; currencies not listed use 100.
MINOR_UNITS = {"BTC": 100_000_000}


def minor_units(currency: str) -> int:
    return MINOR_UNITS.get(currency, 100)


TRANSACTION_COLUMNS = (
    "transaction_id",
    "source_account",
    "destination_account",
    "timestamp",
    "amount_minor",
    "currency",
    "payment_type",
    "dataset_id",
)
OUTCOME_COLUMNS = ("transaction_id", "is_suspicious", "label_available_at")


class DataValidationError(ValueError):
    """Raised when input records do not satisfy the data contract."""


@dataclass(frozen=True, slots=True)
class Transaction:
    transaction_id: str
    source_account: str
    destination_account: str
    timestamp: pd.Timestamp
    amount_minor: int
    currency: str
    payment_type: str
    dataset_id: str


@dataclass(frozen=True, slots=True)
class Outcome:
    transaction_id: str
    is_suspicious: int
    label_available_at: pd.Timestamp


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    transaction_id: str
    schema_version: str
    as_of: pd.Timestamp
    values: dict[str, float]


@dataclass(frozen=True, slots=True)
class Prediction:
    transaction_id: str
    raw_score: float
    calibrated_probability: float | None
    model_version: str
    scoring_ms: float


@dataclass(frozen=True, slots=True)
class Alert:
    alert_id: str
    transaction_ids: tuple[str, ...]
    queued_at: pd.Timestamp
    evidence_refs: tuple[str, ...]
    score: float
    review_state: str = "unreviewed"


def validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, de-duplicated copy sorted by (timestamp, transaction_id).

    Exact duplicate records are dropped. Two different records sharing an ID are an error.
    """
    missing = [c for c in TRANSACTION_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(f"missing transaction columns: {missing}")
    out = frame.loc[:, list(TRANSACTION_COLUMNS)].copy()
    if out.isna().any().any():
        raise DataValidationError("transaction records contain empty values")
    for column in ("transaction_id", "source_account", "destination_account"):
        out[column] = out[column].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    if not pd.api.types.is_integer_dtype(out["amount_minor"]):
        raise DataValidationError("amount_minor must be an integer number of minor units")
    if (out["amount_minor"] <= 0).any():
        raise DataValidationError("amount_minor must be positive")
    unknown = sorted(set(out["payment_type"]) - set(PAYMENT_TYPES))
    if unknown:
        raise DataValidationError(f"unknown payment types: {unknown}")
    unknown = sorted(set(out["currency"]) - set(CURRENCIES))
    if unknown:
        raise DataValidationError(f"unknown currencies: {unknown}")
    out = out.drop_duplicates()
    repeated = out.loc[out["transaction_id"].duplicated(), "transaction_id"]
    if not repeated.empty:
        raise DataValidationError(f"conflicting records for transaction IDs: {list(repeated[:5])}")
    return out.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)


def validate_outcomes(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OUTCOME_COLUMNS if c not in frame.columns]
    if missing:
        raise DataValidationError(f"missing outcome columns: {missing}")
    out = frame.loc[:, list(OUTCOME_COLUMNS)].copy()
    out["transaction_id"] = out["transaction_id"].astype(str)
    out["label_available_at"] = pd.to_datetime(out["label_available_at"], utc=True)
    if not out["is_suspicious"].isin([0, 1]).all():
        raise DataValidationError("is_suspicious must be 0 or 1")
    if out["transaction_id"].duplicated().any():
        raise DataValidationError("duplicate outcome rows")
    return out.reset_index(drop=True)
