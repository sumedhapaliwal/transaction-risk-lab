"""Analyst application. Reads a prepared run directory; it never trains a model.

Start it with `transaction-risk demo`.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import charts  # noqa: E402

from transaction_risk import pipeline  # noqa: E402
from transaction_risk.data.contracts import minor_units  # noqa: E402
from transaction_risk.models.baselines import MODEL_TITLES  # noqa: E402
from transaction_risk.replay import snapshot  # noqa: E402
from transaction_risk.service.store import (  # noqa: E402
    MAX_NOTE_LENGTH,
    REVIEW_STATES,
    Store,
)

ALERT_CHOICES = 500
RUN_DIR = Path(os.environ.get("TRANSACTION_RISK_RUN_DIR", "artifacts/demo"))

st.set_page_config(page_title="Transaction Risk Lab", layout="wide")


@st.cache_data(show_spinner="Loading saved run")
def load_run(run_dir: str, stamp: float) -> dict:
    """``stamp`` is the manifest time, so a rebuilt run is picked up."""
    path = Path(run_dir)
    transactions, _, _ = pipeline.load_data(path)
    features = pd.read_csv(path / "features.csv")
    return {
        "transactions": transactions,
        "features": features,
        "predictions": pd.read_csv(path / "predictions.csv"),
        "selection": pipeline.read_json(path / "selection.json"),
        "metrics": pipeline.read_json(path / "metrics.json"),
        "manifest": pipeline.read_json(path / "manifest.json"),
    }


if not pipeline.is_complete(RUN_DIR):
    st.title("Transaction Risk Lab")
    st.warning(
        f"No trained run found in `{RUN_DIR}`. Run `uv run transaction-risk demo` to generate "
        "data, train both models and evaluate them."
    )
    st.stop()

run = load_run(str(RUN_DIR), (RUN_DIR / "manifest.json").stat().st_mtime)
transactions: pd.DataFrame = run["transactions"]
metrics = run["metrics"]
test = next(s for s in metrics["splits"] if s["split"] == "test")
test_start = pd.Timestamp(test["from"])
test_events = transactions[transactions["timestamp"] >= test_start]
first_time = test_events["timestamp"].iloc[0].to_pydatetime()
last_time = test_events["timestamp"].iloc[-1].to_pydatetime()
default_time = first_time + min(timedelta(days=7), (last_time - first_time) / 2)
data_label = {
    "synthetic": "generated events, not real payments",
    "ibm-aml": "IBM AML synthetic data imported from a local file, not real payments",
}[metrics["dataset"]["kind"]]
period_hours = metrics["period_hours"]
step = timedelta(hours=period_hours)
step_label = "1 day" if period_hours == 24 else f"{period_hours} h"

# -- replay controls --------------------------------------------------------
if "as_of" not in st.session_state:
    st.session_state.as_of = default_time


def shift(delta: timedelta) -> None:
    st.session_state.as_of = min(last_time, max(first_time, st.session_state.as_of + delta))


def next_event() -> None:
    later = test_events[test_events["timestamp"] > st.session_state.as_of]
    if not later.empty:
        st.session_state.as_of = later["timestamp"].iloc[0].to_pydatetime()


def previous_event() -> None:
    earlier = test_events[test_events["timestamp"] < st.session_state.as_of]
    if not earlier.empty:
        st.session_state.as_of = earlier["timestamp"].iloc[-1].to_pydatetime()


def reset() -> None:
    st.session_state.as_of = first_time


with st.sidebar:
    st.markdown("**Data: synthetic**")
    st.caption(f"{metrics['dataset']['id']}: {data_label}. All times are UTC.")
    model = st.radio(
        "Scoring model",
        list(metrics["models"]),
        index=list(metrics["models"]).index("graph"),
        format_func=MODEL_TITLES.get,
    )
    policy = st.radio(
        "Alert threshold (chosen on validation)",
        ["capacity", "f1"],
        format_func={"capacity": "Review capacity", "f1": "Best F1"}.get,
    )
    threshold = run["selection"]["operating_points"][model][policy]
    st.caption(f"Calibrated probability at or above {threshold:.4f} raises an alert.")
    st.divider()
    st.markdown("**Replay clock**")
    st.slider(
        "Replay time",
        min_value=first_time,
        max_value=last_time,
        key="as_of",
        step=timedelta(minutes=1),
        format="MMM D, HH:mm",
    )
    left, right = st.columns(2)
    left.button("- 1 event", on_click=previous_event, width="stretch")
    right.button("+ 1 event", on_click=next_event, width="stretch")
    left.button(f"- {step_label}", on_click=shift, args=(-step,), width="stretch")
    right.button(f"+ {step_label}", on_click=shift, args=(step,), width="stretch")
    st.button("Reset to start of period", on_click=reset, width="stretch")

as_of = pd.Timestamp(st.session_state.as_of)
if as_of.tzinfo is None:
    as_of = as_of.tz_localize("UTC")
queue = snapshot.alert_queue(transactions, run["predictions"], model, threshold, as_of)
# Analyst notes, shared with the HTTP service. They never feed training or evaluation.
notes = Store(RUN_DIR / "service.sqlite", run["manifest"]["source_sha256"])
queue["review_state"] = queue["alert_id"].map(notes.review_states()).fillna("unreviewed")
replayed = snapshot.visible(test_events, as_of)

st.title("Transaction Risk Lab")
st.caption(
    f"Synthetic data | replay time {as_of:%Y-%m-%d %H:%M} UTC | "
    f"model `{metrics['models'][model]['model_version']}`"
)
overview, replay_tab, investigate, experiments = st.tabs(
    ["Overview", "Replay", "Investigation", "Experiments"]
)


TABLE_COLUMNS = {
    "alert_id": "Alert",
    "transaction_id": "Transaction",
    "timestamp": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm"),
    "source_account": "From",
    "destination_account": "To",
    "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
    "currency": "Currency",
    "payment_type": "Type",
    "calibrated_probability": st.column_config.NumberColumn("Score", format="%.3f"),
    "review_state": "Review state",
}


def interval_text(value, sign: str = "") -> str:
    if value is None:
        return "not reported (too few blocks)"
    return f"{value[0]:{sign}.3f} to {value[1]:{sign}.3f}"


with overview:
    data = metrics["dataset"]
    row = st.columns(4)
    row[0].metric("Events in dataset", f"{data['events']:,}")
    row[1].metric("Accounts", f"{data['accounts']:,}")
    row[2].metric("Held-out events replayed", f"{len(replayed):,} of {len(test_events):,}")
    row[3].metric("Alerts so far", f"{len(queue):,}")
    st.markdown(
        f"Held-out period: **{test_start:%Y-%m-%d %H:%M}** to "
        f"**{pd.Timestamp(test['to_exclusive']):%Y-%m-%d %H:%M}** UTC (exclusive). "
        f"Seed {data['seed']}."
    )
    st.subheader("Held-out results")
    st.caption(
        "Retrospective: computed over the whole held-out period with labels that became "
        "available afterwards. These figures do not move with the replay clock."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": MODEL_TITLES[name],
                    "Average precision": entry["test"]["average_precision"],
                    "95% interval": interval_text(
                        metrics["confidence"]["average_precision_95"][name]
                    ),
                    "Brier score": entry["test"]["brier"],
                    "Prevalence": test["prevalence"],
                }
                for name, entry in metrics["models"].items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Splits")
    st.dataframe(pd.DataFrame(metrics["splits"]), hide_index=True, width="stretch")

with replay_tab:
    if replayed.empty:
        st.info("No held-out events have happened yet. Move the replay clock forward.")
    else:
        current = replayed.iloc[-1]
        saved = run["predictions"]
        saved = saved[(saved["model"] == model) & (saved["split"] == "test")].set_index(
            "transaction_id"
        )["calibrated_probability"]
        score = float(saved[current["transaction_id"]])
        row = st.columns(4)
        row[0].metric("Current event", current["transaction_id"])
        current_amount = current["amount_minor"] / minor_units(current["currency"])
        row[1].metric(f"Amount ({current['currency']})", f"{current_amount:,.2f}")
        row[2].metric("Score", f"{score:.3f}")
        row[3].metric("Status", "Alert" if score >= threshold else "No alert")
        st.markdown(
            f"`{current['source_account']}` paid `{current['destination_account']}` by "
            f"{current['payment_type']} at {current['timestamp']:%Y-%m-%d %H:%M} UTC"
        )
        left, right = st.columns([1, 1])
        with left:
            st.subheader("Latest events")
            latest = replayed.tail(15).iloc[::-1].assign(amount=snapshot.amounts)
            latest["calibrated_probability"] = latest["transaction_id"].map(saved)
            st.dataframe(
                latest[[c for c in TABLE_COLUMNS if c in latest.columns]],
                column_config=TABLE_COLUMNS,
                hide_index=True,
                width="stretch",
            )
        with right:
            st.subheader("Current parties, previous 7 days")
            accounts = [current["source_account"], current["destination_account"]]
            edges = snapshot.neighbourhood(transactions, accounts, as_of, lookback_days=7)
            st.plotly_chart(
                charts.network(edges, accounts, current["transaction_id"], "current transfer"),
                width="stretch",
                key="replay_network",
            )
            st.caption("Orange arrow: the current transfer, whether or not it raised an alert.")
    st.subheader("Alert queue")
    if queue.empty:
        st.info("No alerts at this replay time for the selected model and threshold.")
    else:
        shown = queue.assign(amount=snapshot.amounts)[list(TABLE_COLUMNS)]
        st.dataframe(shown, column_config=TABLE_COLUMNS, hide_index=True, width="stretch")
        st.download_button(
            "Download alert queue (CSV)",
            shown.to_csv(index=False),
            file_name=f"alerts-{model}-{as_of:%Y%m%dT%H%M}.csv",
            mime="text/csv",
        )

with investigate:
    if queue.empty:
        st.info("Nothing to investigate yet: there are no alerts at this replay time.")
    else:
        labels = {
            r.transaction_id: f"{r.alert_id} | score {r.calibrated_probability:.3f} | "
            f"{r.timestamp:%m-%d %H:%M}"
            for r in queue.head(ALERT_CHOICES).itertuples()
        }
        if len(queue) > ALERT_CHOICES:
            st.caption(f"The {ALERT_CHOICES} highest-scoring of {len(queue):,} alerts are listed.")
        chosen = st.selectbox("Alert", list(labels), format_func=labels.get)
        bundle = snapshot.evidence_bundle(
            transactions, run["features"], run["predictions"], model, threshold, chosen
        )
        moment = pd.Timestamp(bundle["as_of"])
        event = bundle["transaction"]
        accounts = [event["source_account"], event["destination_account"]]
        history = snapshot.history_for_alert(transactions, chosen)
        st.caption(
            f"As of {moment:%Y-%m-%d %H:%M} UTC, when the alert was created. Later activity "
            "and outcome labels are not shown."
        )
        row = st.columns(4)
        row[0].metric("Score", f"{bundle['score']['calibrated_probability']:.3f}")
        event_amount = event["amount_minor"] / minor_units(event["currency"])
        row[1].metric(f"Amount ({event['currency']})", f"{event_amount:,.2f}")
        row[2].metric("From", accounts[0])
        row[3].metric("To", accounts[1])

        st.caption(
            f"Model `{bundle['score']['model_version']}`, features "
            f"`{bundle['feature_schema']}`, alert threshold {threshold:.4f}."
        )

        st.subheader("Supporting observations")
        st.caption(
            "Facts about the earlier history. They are not the model's reasons for the score and "
            "do not show wrongdoing."
        )
        for note in bundle["observations"] or ["None of the listed history patterns apply."]:
            st.markdown(f"- {note}")

        st.subheader("Account relationships")
        controls = st.columns(2)
        lookback = controls[0].select_slider(
            "Look-back window (days)", options=[1, 3, 7, 14, 30], value=7
        )
        hops = controls[1].radio("Steps from the two parties", [1, 2], horizontal=True)
        edges = snapshot.neighbourhood(history, accounts, moment, lookback, hops)
        st.plotly_chart(
            charts.network(edges, accounts, chosen, "alerted transfer"),
            width="stretch",
            key="alert_network",
        )
        st.caption(
            f"{len(edges)} transfers shown (limit 80). Blue: the two parties. Orange arrow: the "
            "alerted transfer."
        )

        st.subheader("Timeline")
        account = st.radio("Account", accounts, horizontal=True)
        timeline = snapshot.account_timeline(history, account, moment)
        st.plotly_chart(
            charts.timeline(timeline, account, chosen), width="stretch", key="alert_timeline"
        )
        records = timeline.iloc[::-1].head(100)
        st.dataframe(
            records[[c for c in TABLE_COLUMNS if c in records.columns]],
            column_config=TABLE_COLUMNS,
            hide_index=True,
            width="stretch",
        )

        st.subheader("Linked earlier alerts")
        linked = queue[
            (queue["timestamp"] < moment)
            & (queue["source_account"].isin(accounts) | queue["destination_account"].isin(accounts))
        ]
        if linked.empty:
            st.write("No earlier held-out alerts involve either account.")
        else:
            st.dataframe(
                linked.assign(amount=snapshot.amounts)[list(TABLE_COLUMNS)],
                column_config=TABLE_COLUMNS,
                hide_index=True,
                width="stretch",
            )

        with st.expander("Feature values at scoring time"):
            st.dataframe(
                pd.DataFrame(bundle["features"].items(), columns=["Feature", "Value"]),
                hide_index=True,
                width="stretch",
            )
        st.subheader("Analyst notes")
        st.caption(
            "Your working notes. They are not outcome labels and are never used to train or "
            "evaluate a model."
        )
        for entry in notes.annotations(bundle["alert_id"]):
            st.markdown(f"**{entry['state']}** ({entry['created_utc'][:19]} UTC)")
            if entry["note"]:
                st.text(entry["note"])
        with st.form("annotation", clear_on_submit=True):
            state = st.selectbox("Review state", REVIEW_STATES)
            note = st.text_area("Note", max_chars=MAX_NOTE_LENGTH)
            if st.form_submit_button("Save note"):
                notes.annotate(bundle["alert_id"], state, note)
                st.rerun()
        st.download_button(
            "Download evidence (JSON)",
            json.dumps(bundle, indent=2),
            file_name=f"{bundle['alert_id']}.json",
            mime="application/json",
        )

with experiments:
    st.caption(
        "Held-out period, synthetic data. Average precision is scikit-learn's step-wise "
        "average_precision_score. Retrospective labels."
    )
    gap = (
        metrics["models"]["graph"]["test"]["average_precision"]
        - metrics["models"]["tabular"]["test"]["average_precision"]
    )
    difference = metrics["confidence"]["differences_95"]["graph minus tabular"]
    st.markdown(
        f"Graph minus tabular average precision: **{gap:+.3f}** (95% interval "
        f"{interval_text(difference, '+')}; {metrics['confidence']['method']}, "
        f"{metrics['confidence']['blocks']} blocks). One seed."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Precision and recall")
        st.plotly_chart(charts.pr_curves(metrics["models"]), width="stretch")
    with right:
        st.subheader("Calibration")
        st.plotly_chart(charts.calibration(metrics["models"]), width="stretch")
    st.subheader("Operating points chosen on validation")
    st.dataframe(
        pd.DataFrame(
            [
                {"model": name, "policy": key, **values}
                for name, entry in metrics["models"].items()
                for key, values in entry["test"]["operating_points"].items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Review budget")
    st.caption(
        f"The K highest scores of each completed {period_hours}-hour period. This is an offline "
        "ranking measure, not a live alerting rule."
    )
    left, right = st.columns(2)
    left.plotly_chart(charts.top_k(metrics["models"], "precision"), width="stretch")
    right.plotly_chart(charts.top_k(metrics["models"], "recall"), width="stretch")
    st.subheader("Failure slices (at the best-F1 threshold)")
    pattern_rows = [
        {"model": name, **row}
        for name, entry in metrics["models"].items()
        for row in entry["test"]["pattern_slices"]
    ]
    if pattern_rows:
        st.caption("Pattern names are generator truth, used only for evaluation.")
        st.dataframe(pd.DataFrame(pattern_rows), hide_index=True, width="stretch")
    st.dataframe(
        pd.DataFrame(
            [
                {"model": name, **row}
                for name, entry in metrics["models"].items()
                for row in entry["test"]["account_slices"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    left, middle, _ = st.columns(3)
    left.download_button(
        "Download metrics (JSON)",
        json.dumps(metrics, indent=2),
        file_name="metrics.json",
        mime="application/json",
    )
    middle.download_button(
        "Download predictions (CSV)",
        run["predictions"].to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
    )
