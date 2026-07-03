"""Import a local IBM AML transaction CSV into the project's data contract.

The file is not downloaded or redistributed by this project. The expected header is that of the
``*_Trans.csv`` files of the IBM "Transactions for Anti Money Laundering" release (IBM's data is
itself synthetic):

    Timestamp, From Bank, Account, To Bank, Account, Amount Received, Receiving Currency,
    Amount Paid, Payment Currency, Payment Format, Is Laundering

Choices made here:

* accounts are identified as ``bank:account``, kept as text so leading zeros survive;
* the paid amount and payment currency describe the transfer;
* a contiguous time window is taken, so the history inside it is complete;
* rows that cannot be used are reported with a reason, not silently dropped;
* fully identical rows are kept by default, since they may be separate transfers, and counted;
* the file has no label timing, so ``label_available_at`` is simulated.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import minor_units, validate_outcomes, validate_transactions

# Header as pandas reads it: the second "Account" column is renamed "Account.1".
EXPECTED_HEADER = (
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
)
TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"
CURRENCY_CODES = {
    "US Dollar": "USD",
    "Euro": "EUR",
    "Bitcoin": "BTC",
    "Yuan": "CNY",
    "Yen": "JPY",
    "Rupee": "INR",
    "Ruble": "RUB",
    "UK Pound": "GBP",
    "Australian Dollar": "AUD",
    "Canadian Dollar": "CAD",
    "Swiss Franc": "CHF",
    "Mexican Peso": "MXN",
    "Shekel": "ILS",
    "Brazil Real": "BRL",
    "Saudi Riyal": "SAR",
}
PAYMENT_FORMATS = {
    "ACH": "ach",
    "Cheque": "cheque",
    "Credit Card": "card",
    "Wire": "wire",
    "Cash": "cash",
    "Bitcoin": "bitcoin",
    "Reinvestment": "reinvestment",
}
REJECTED_SAMPLE_LIMIT = 10_000


class IbmImportError(ValueError):
    """The source file cannot be imported."""


@dataclass(frozen=True)
class IngestConfig:
    max_events: int = 200_000
    start: str = ""  # ISO date or time; empty means the first event in the file
    label_delay_min_hours: float = 1.0
    label_delay_max_hours: float = 12.0
    seed: int = 7
    drop_identical: bool = False
    chunk_rows: int = 100_000

    def __post_init__(self) -> None:
        if self.max_events < 1 or self.chunk_rows < 1:
            raise ValueError("max_events and chunk_rows must be positive")
        if not 0 <= self.label_delay_min_hours <= self.label_delay_max_hours:
            raise ValueError("label delay bounds must satisfy 0 <= min <= max")


@dataclass
class ImportResult:
    transactions: pd.DataFrame
    outcomes: pd.DataFrame
    rejected: pd.DataFrame
    report: dict


def _chunks(path: Path, rows: int, columns: list[str] | None = None) -> Iterator[pd.DataFrame]:
    header = tuple(pd.read_csv(path, nrows=0).columns)
    if header != EXPECTED_HEADER:
        raise IbmImportError(
            f"unexpected header in {path.name}: {list(header)}; expected {list(EXPECTED_HEADER)}"
        )
    yield from pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=rows, usecols=columns)


def _timestamps(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.str.strip(), format=TIMESTAMP_FORMAT, errors="coerce", utc=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _scan(path: Path, config: IngestConfig) -> dict:
    """First pass over timestamps and labels: file totals and the window to keep."""
    stamps: list[np.ndarray] = []
    rows = positives = 0
    for chunk in _chunks(path, config.chunk_rows, ["Timestamp", "Is Laundering"]):
        rows += len(chunk)
        positives += int((chunk["Is Laundering"].str.strip() == "1").sum())
        parsed = _timestamps(chunk["Timestamp"]).dropna()
        stamps.append(parsed.dt.as_unit("s").astype("int64").to_numpy())
    every = np.concatenate(stamps) if stamps else np.array([], dtype="int64")
    if not len(every):
        raise IbmImportError(f"no readable timestamps in {path.name}")
    start = int(every.min())
    if config.start:
        requested = pd.Timestamp(config.start)
        requested = (
            requested.tz_localize("UTC")
            if requested.tzinfo is None
            else requested.tz_convert("UTC")
        )
        start = int(requested.timestamp())
    eligible = every[every >= start]
    if not len(eligible):
        raise IbmImportError("no events at or after the requested start")
    position = min(config.max_events, len(eligible)) - 1
    end = int(np.partition(eligible, position)[position])
    return {
        "rows": rows,
        "positives": positives,
        "first": int(every.min()),
        "last": int(every.max()),
        "start": start,
        "end": end,
    }


def _minor(text: str, factor: int) -> int | None:
    try:
        value = Decimal(text.strip())
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    minor = int((value * factor).to_integral_value(ROUND_HALF_EVEN))
    return minor if minor > 0 else None


def _convert(chunk: pd.DataFrame) -> pd.DataFrame:
    """Map one chunk to contract columns plus a ``reason`` for unusable rows."""
    stripped = {c: chunk[c].str.strip() for c in EXPECTED_HEADER}
    currency = stripped["Payment Currency"].map(CURRENCY_CODES)
    payment = stripped["Payment Format"].map(PAYMENT_FORMATS)
    amounts = [
        None if pd.isna(code) else _minor(text, minor_units(code))
        for text, code in zip(stripped["Amount Paid"], currency, strict=True)
    ]
    out = pd.DataFrame(
        {
            "source_account": stripped["From Bank"] + ":" + stripped["Account"],
            "destination_account": stripped["To Bank"] + ":" + stripped["Account.1"],
            "timestamp": _timestamps(chunk["Timestamp"]),
            "amount_minor": pd.array(amounts, dtype="Int64"),
            "currency": currency,
            "payment_type": payment,
            "is_suspicious": stripped["Is Laundering"],
        },
        index=chunk.index,
    )
    missing_party = (
        (stripped["From Bank"] == "")
        | (stripped["Account"] == "")
        | (stripped["To Bank"] == "")
        | (stripped["Account.1"] == "")
    )
    # Later assignments win, so the most basic problem is listed last.
    reason = pd.Series("", index=chunk.index, dtype="object")
    reason[out["amount_minor"].isna()] = "amount_not_positive_or_unreadable"
    reason[payment.isna()] = "unknown_payment_format"
    reason[currency.isna()] = "unknown_currency"
    reason[~stripped["Is Laundering"].isin(["0", "1"])] = "invalid_label"
    reason[missing_party] = "missing_bank_or_account"
    reason[out["timestamp"].isna()] = "bad_timestamp"
    return out.assign(reason=reason)


def read_ibm(path: Path, config: IngestConfig) -> ImportResult:
    """Read the configured window of ``path``. Deterministic for a given file and configuration."""
    path = Path(path)
    scan = _scan(path, config)
    low = pd.Timestamp(scan["start"], unit="s", tz="UTC")
    high = pd.Timestamp(scan["end"], unit="s", tz="UTC")

    kept: list[pd.DataFrame] = []
    rejected: list[pd.DataFrame] = []
    reasons: Counter[str] = Counter()
    identical = offset = 0
    seen: set[int] = set()
    for chunk in _chunks(path, config.chunk_rows):
        chunk.index = pd.RangeIndex(offset, offset + len(chunk))
        offset += len(chunk)
        stamps = _timestamps(chunk["Timestamp"])
        chunk = chunk[stamps.isna() | ((stamps >= low) & (stamps <= high))]
        if chunk.empty:
            continue
        converted = _convert(chunk)
        hashes = pd.util.hash_pandas_object(chunk, index=False)
        repeated = hashes.duplicated() | hashes.isin(seen)
        seen.update(hashes.tolist())
        repeated &= converted["reason"] == ""
        identical += int(repeated.sum())
        if config.drop_identical:
            converted.loc[repeated, "reason"] = "identical_repeat"
        bad = converted["reason"] != ""
        reasons.update(converted.loc[bad, "reason"])
        if sum(len(r) for r in rejected) < REJECTED_SAMPLE_LIMIT:
            rejected.append(
                pd.DataFrame(
                    {"data_row": converted.index[bad] + 1, "reason": converted.loc[bad, "reason"]}
                )
            )
        kept.append(converted[~bad].drop(columns="reason"))

    table = pd.concat(kept) if kept else pd.DataFrame()
    if table.empty:
        raise IbmImportError("no usable rows in the selected window")
    ids = [f"IBM{row:010d}" for row in table.index]
    delay_hours = np.random.default_rng(config.seed).uniform(
        config.label_delay_min_hours, config.label_delay_max_hours, len(table)
    )
    labels = table["is_suspicious"].astype("int64").to_numpy()
    transactions = pd.DataFrame(
        {
            "transaction_id": ids,
            "source_account": table["source_account"].to_numpy(),
            "destination_account": table["destination_account"].to_numpy(),
            "timestamp": table["timestamp"].array,
            "amount_minor": table["amount_minor"].astype("int64").to_numpy(),
            "currency": table["currency"].to_numpy(),
            "payment_type": table["payment_type"].to_numpy(),
            "dataset_id": f"ibm-aml-{path.stem}",
        }
    )
    outcomes = pd.DataFrame(
        {
            "transaction_id": ids,
            "is_suspicious": labels,
            "label_available_at": table["timestamp"].array
            + pd.to_timedelta(np.round(delay_hours * 3600), unit="s"),
        }
    )
    transactions = validate_transactions(transactions)
    by_day = (
        pd.DataFrame({"day": table["timestamp"].dt.date.astype(str), "positive": labels})
        .groupby("day")["positive"]
        .agg(["size", "sum"])
    )
    span_hours = (transactions["timestamp"].iloc[-1] - transactions["timestamp"].iloc[0]) / (
        pd.Timedelta(hours=1)
    )

    def stamp(seconds: int) -> str:
        return pd.Timestamp(seconds, unit="s", tz="UTC").isoformat()

    report = {
        "source_file": path.name,
        "source_sha256": file_sha256(path),
        "config": asdict(config),
        "file": {
            "rows": scan["rows"],
            "positives": scan["positives"],
            "prevalence": scan["positives"] / scan["rows"],
            "first_event": stamp(scan["first"]),
            "last_event": stamp(scan["last"]),
        },
        "subset": {
            "rows": int(len(transactions)),
            "positives": int(labels.sum()),
            "prevalence": float(labels.mean()),
            "first_event": transactions["timestamp"].iloc[0].isoformat(),
            "last_event": transactions["timestamp"].iloc[-1].isoformat(),
            "span_hours": float(span_hours),
            "by_day": [
                {"day": day, "events": int(row["size"]), "positives": int(row["sum"])}
                for day, row in by_day.iterrows()
            ],
            "currencies": sorted(transactions["currency"].unique().tolist()),
        },
        "rejected": dict(sorted(reasons.items())),
        "identical_rows": identical,
        "identical_rows_dropped": config.drop_identical,
        "label_timing": "simulated: the source file has no label availability times",
    }
    bad_rows = (
        pd.concat(rejected).head(REJECTED_SAMPLE_LIMIT)
        if rejected
        else pd.DataFrame(columns=["data_row", "reason"])
    )
    return ImportResult(transactions, validate_outcomes(outcomes), bad_rows, report)
