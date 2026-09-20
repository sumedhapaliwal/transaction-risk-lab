"""Local HTTP service over a prepared run.

It shares the feature, replay and evidence functions with the application. There is no
authentication: bind it to localhost (the default of `transaction-risk serve`).

Only the models that score from the shared feature set (rules, tabular, graph) score submitted
events. Saved predictions of the optional neural models can be read but not extended.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from . import __version__, pipeline
from .data.contracts import CURRENCIES, PAYMENT_TYPES
from .replay import snapshot
from .service.scoring import ScoringConflict, ScoringSession
from .service.store import MAX_NOTE_LENGTH, REVIEW_STATES, Store, StoreMismatch

MAX_BATCH = 100
MAX_PAGE = 500
STORE_NAME = "service.sqlite"

Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:\-]+$")]
Limit = Annotated[int, Query(ge=1, le=MAX_PAGE)]
Offset = Annotated[int, Query(ge=0)]
Policy = Literal["f1", "capacity"]


class EventIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: Identifier
    source_account: Identifier
    destination_account: Identifier
    timestamp: datetime
    amount_minor: Annotated[StrictInt, Field(gt=0, le=10**18)]
    currency: Literal[CURRENCIES]
    payment_type: Literal[PAYMENT_TYPES]


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: Annotated[list[EventIn], Field(min_length=1, max_length=MAX_BATCH)]


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of: datetime


class AnnotationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal[REVIEW_STATES]
    note: Annotated[str, Field(max_length=MAX_NOTE_LENGTH)] = ""


def _utc(value: datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _records(frame: pd.DataFrame) -> list[dict]:
    out = frame.copy()
    for column in out.columns:
        if isinstance(out[column].dtype, pd.DatetimeTZDtype):
            out[column] = out[column].map(lambda v: v.isoformat())
    return out.astype(object).where(out.notna(), None).to_dict("records")


def create_app(run_dir: Path) -> FastAPI:
    run_dir = Path(run_dir)
    if not pipeline.is_complete(run_dir):
        raise FileNotFoundError(
            f"no evaluated run in {run_dir}; run `transaction-risk demo --no-serve` first"
        )
    config = pipeline.load_config(run_dir)
    transactions, _, _ = pipeline.load_data(run_dir)  # outcomes are deliberately not kept
    features = pd.read_csv(run_dir / "features.csv")
    predictions = pd.read_csv(run_dir / "predictions.csv")
    selection = pipeline.read_json(run_dir / "selection.json")
    metrics = pipeline.read_json(run_dir / "metrics.json")
    thresholds = selection["operating_points"]
    models = pipeline.load_models(run_dir)
    versions = {name: entry["model_version"] for name, entry in metrics["models"].items()}
    store = Store(run_dir / STORE_NAME, pipeline.data_checksum(run_dir))
    session = ScoringSession(
        transactions,
        models,
        thresholds,
        store,
        metrics["dataset"]["id"],
        config.models.history_max_events,
    )
    by_id = transactions.set_index("transaction_id", drop=False)

    app = FastAPI(
        title="Transaction Risk Lab",
        version=__version__,
        description="Local research service over synthetic transaction data. No authentication.",
    )

    def resolve_model(model: str) -> str:
        """Accept a model name or an exact saved version."""
        if model in versions:
            return model
        for name, version in versions.items():
            if version == model:
                return name
        raise HTTPException(404, f"unknown model or version; available: {versions}")

    @app.exception_handler(ScoringConflict)
    async def conflict(_: Request, error: ScoringConflict) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(StoreMismatch)
    async def stale(_: Request, error: StoreMismatch) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(ValueError)
    async def invalid(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "events": int(len(transactions))}

    @app.get("/run")
    def run_metadata() -> dict:
        return {
            "dataset": metrics["dataset"],
            "splits": metrics["splits"],
            "models": versions,
            "thresholds": thresholds,
        }

    @app.get("/transactions")
    def replay(
        start: datetime,
        end: datetime,
        model: str = "graph",
        limit: Limit = 100,
        offset: Offset = 0,
    ) -> dict:
        """Events in [start, end] in time order, with any saved score."""
        name = resolve_model(model)
        low, high = _utc(start), _utc(end)
        if high < low:
            raise HTTPException(422, "end is before start")
        rows = transactions[
            (transactions["timestamp"] >= low) & (transactions["timestamp"] <= high)
        ]
        page = rows.iloc[offset : offset + limit]
        saved = predictions[predictions["model"] == name].set_index("transaction_id")
        page = page.join(saved["calibrated_probability"], on="transaction_id")
        return {"total": int(len(rows)), "offset": offset, "items": _records(page)}

    @app.get("/session")
    def session_status() -> dict:
        return session.status

    @app.post("/score")
    def score(request: ScoreRequest) -> dict:
        events = []
        for event in request.events:
            values = event.model_dump()
            values["timestamp"] = _utc(event.timestamp)
            events.append(values)
        return {"results": session.submit(events)}

    @app.post("/replay/reset")
    def reset(request: ResetRequest) -> dict:
        session.reset(_utc(request.as_of))
        return session.status

    @app.get("/alerts")
    def alerts(
        model: str = "graph",
        policy: Policy = "capacity",
        as_of: datetime | None = None,
        limit: Limit = 50,
        offset: Offset = 0,
    ) -> dict:
        name = resolve_model(model)
        moment = transactions["timestamp"].iloc[-1] if as_of is None else _utc(as_of)
        queue = snapshot.alert_queue(
            transactions, predictions, name, thresholds[name][policy], moment
        )
        states = store.review_states()
        page = queue.iloc[offset : offset + limit].copy()
        page["review_state"] = page["alert_id"].map(states).fillna("unreviewed")
        columns = [
            "alert_id",
            "transaction_id",
            "timestamp",
            "source_account",
            "destination_account",
            "amount_minor",
            "currency",
            "calibrated_probability",
            "review_state",
        ]
        return {
            "model_version": versions[name],
            "threshold": thresholds[name][policy],
            "total": int(len(queue)),
            "offset": offset,
            "items": _records(page[columns]),
        }

    def evidence_for(transaction_id: str, model: str, policy: str) -> dict:
        name = resolve_model(model)
        if transaction_id not in by_id.index:
            raise HTTPException(404, "unknown transaction")
        try:
            return snapshot.evidence_bundle(
                transactions,
                features,
                predictions,
                name,
                thresholds[name][policy],
                transaction_id,
            )
        except KeyError as error:
            raise HTTPException(404, "no saved prediction for this transaction") from error

    @app.get("/alerts/{transaction_id}")
    def alert_detail(
        transaction_id: Identifier, model: str = "graph", policy: Policy = "capacity"
    ) -> dict:
        bundle = evidence_for(transaction_id, model, policy)
        return {"evidence": bundle, "annotations": store.annotations(bundle["alert_id"])}

    @app.get("/alerts/{transaction_id}/evidence")
    def export_evidence(
        response: Response,
        transaction_id: Identifier,
        model: str = "graph",
        policy: Policy = "capacity",
    ) -> dict:
        bundle = evidence_for(transaction_id, model, policy)
        response.headers["Content-Disposition"] = (
            f'attachment; filename="{bundle["alert_id"]}.json"'
        )
        return bundle

    @app.post("/alerts/{transaction_id}/annotations", status_code=201)
    def annotate(
        transaction_id: Identifier,
        request: AnnotationRequest,
        model: str = "graph",
        policy: Policy = "capacity",
    ) -> dict:
        bundle = evidence_for(transaction_id, model, policy)
        held_out = predictions[
            (predictions["transaction_id"] == transaction_id) & (predictions["split"] == "test")
        ]
        if held_out.empty or not bundle["score"]["is_alert"]:
            raise HTTPException(409, "this transaction is not an alert under that model and policy")
        return store.annotate(bundle["alert_id"], request.state, request.note)

    @app.get("/accounts/{account}/history")
    def account_history(
        account: Identifier, as_of: datetime | None = None, limit: Limit = 100
    ) -> dict:
        moment = transactions["timestamp"].iloc[-1] if as_of is None else _utc(as_of)
        rows = snapshot.account_timeline(transactions, account, moment)
        if rows.empty:
            raise HTTPException(404, "no activity for this account at that time")
        return {"total": int(len(rows)), "items": _records(rows.tail(limit))}

    return app
