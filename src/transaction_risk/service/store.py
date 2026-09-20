"""SQLite persistence for analyst annotations and events submitted for scoring.

Annotations are an analyst's working notes. They are kept apart from source outcomes, are never
read by training or evaluation, and are not treated as ground truth.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

REVIEW_STATES = ("reviewing", "escalated", "dismissed")
MAX_NOTE_LENGTH = 2000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL,
    state TEXT NOT NULL,
    note TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS submitted (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL,
    response TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class StoreMismatch(ValueError):
    """The file now belongs to other data than the process that is using it."""


def _stored_key(path: Path) -> str:
    db = sqlite3.connect(path, timeout=10)
    try:
        row = db.execute("SELECT value FROM session WHERE key = 'dataset'").fetchone()
    except sqlite3.OperationalError:
        return "unknown"
    finally:
        db.close()
    return row[0] if row else "unknown"


class Store:
    """``dataset_key`` identifies the data the notes and events refer to.

    Transaction IDs repeat between datasets, so a file written for other data is set aside under
    another name, never overwritten, and brought back when its data returns. Every later read or
    write checks that the file still belongs to the same data.
    """

    def __init__(self, path: Path, dataset_key: str):
        self.path = Path(path)
        self.key = dataset_key
        if self.path.exists() and _stored_key(self.path) != dataset_key:
            self.path.rename(self._unused_name(_stored_key(self.path)))
        if not self.path.exists():
            earlier = [p for p in self._set_aside(dataset_key) if _stored_key(p) == dataset_key]
            if earlier:
                max(earlier, key=lambda p: p.stat().st_mtime_ns).rename(self.path)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                db.executescript(_SCHEMA)
                db.execute("INSERT OR REPLACE INTO session VALUES ('dataset', ?)", (dataset_key,))
        finally:
            db.close()

    def _set_aside(self, key: str) -> list[Path]:
        return list(self.path.parent.glob(f"{self.path.stem}-{key[:12]}*{self.path.suffix}"))

    def _unused_name(self, key: str) -> Path:
        stem = f"{self.path.stem}-{key[:12]}"
        candidate, number = self.path.with_name(f"{stem}{self.path.suffix}"), 1
        while candidate.exists():
            number += 1
            candidate = self.path.with_name(f"{stem}-{number}{self.path.suffix}")
        return candidate

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if not self.path.exists() or _stored_key(self.path) != self.key:
            raise StoreMismatch(
                "stored notes now belong to other data; restart the application or service"
            )
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    # -- annotations -------------------------------------------------------
    def annotate(self, alert_id: str, state: str, note: str = "") -> dict:
        if state not in REVIEW_STATES:
            raise ValueError(f"state must be one of {list(REVIEW_STATES)}")
        if len(note) > MAX_NOTE_LENGTH:
            raise ValueError(f"note is limited to {MAX_NOTE_LENGTH} characters")
        created = datetime.now(UTC).isoformat(timespec="seconds")
        with self._connect() as db:
            db.execute(
                "INSERT INTO annotations (alert_id, state, note, created_utc) VALUES (?, ?, ?, ?)",
                (alert_id, state, note, created),
            )
        return {"alert_id": alert_id, "state": state, "note": note, "created_utc": created}

    def annotations(self, alert_id: str) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT alert_id, state, note, created_utc FROM annotations "
                "WHERE alert_id = ? ORDER BY id",
                (alert_id,),
            ).fetchall()
        keys = ("alert_id", "state", "note", "created_utc")
        return [dict(zip(keys, row, strict=True)) for row in rows]

    def review_states(self) -> dict[str, str]:
        """Latest state per alert."""
        with self._connect() as db:
            rows = db.execute("SELECT alert_id, state FROM annotations ORDER BY id").fetchall()
        return dict(rows)

    # -- submitted events --------------------------------------------------
    def session_start(self) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT value FROM session WHERE key = 'start'").fetchone()
        return row[0] if row else None

    def reset(self, start: str) -> None:
        """Forget submitted events and remember where the new session starts."""
        with self._connect() as db:
            db.execute("DELETE FROM submitted")
            db.execute("INSERT OR REPLACE INTO session VALUES ('start', ?)", (start,))

    def submitted(self) -> list[tuple[dict, dict]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT payload, response FROM submitted ORDER BY sequence"
            ).fetchall()
        return [(json.loads(payload), json.loads(response)) for payload, response in rows]

    def record(self, items: list[tuple[str, dict, dict]]) -> None:
        """Save a batch atomically: (transaction_id, payload, response)."""
        with self._connect() as db:
            db.executemany(
                "INSERT INTO submitted (transaction_id, payload, response) VALUES (?, ?, ?)",
                [(i, json.dumps(p), json.dumps(r)) for i, p, r in items],
            )
