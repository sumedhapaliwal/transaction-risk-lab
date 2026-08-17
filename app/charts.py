"""Plotly figures for the analyst application."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from transaction_risk.data.contracts import minor_units

BLUE = "#2a78d6"
ORANGE = "#eb6834"
MUTED = "#8a8984"
GRID = "#e6e5e0"
VIOLET = "#4a3aa7"
GREEN = "#17804f"
MAGENTA = "#b8327a"
SERIES = {
    "rules": VIOLET,
    "tabular": BLUE,
    "graph": ORANGE,
    "gnn": GREEN,
    "temporal": MAGENTA,
}


def _style(figure: go.Figure, height: int = 360, **layout) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        legend={"orientation": "h", "y": 1.12, "x": 0},
        **layout,
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def network(
    edges: pd.DataFrame, focus: list[str], highlight: str | None, highlight_label: str
) -> go.Figure:
    """Directed account graph. Arrows point from payer to payee."""
    graph = nx.DiGraph()
    graph.add_nodes_from(focus)
    grouped: dict[tuple[str, str], list] = {}
    for row in edges.itertuples(index=False):
        grouped.setdefault((row.source_account, row.destination_account), []).append(row)
    graph.add_edges_from(grouped)
    position = nx.spring_layout(graph, seed=3, k=1.4 / max(1, len(graph) ** 0.5))

    figure = go.Figure()
    hover_x, hover_y, hover_text, hover_color = [], [], [], []
    for (source, destination), rows in grouped.items():
        x0, y0 = position[source]
        x1, y1 = position[destination]
        marked = any(r.transaction_id == highlight for r in rows)
        color = ORANGE if marked else MUTED
        figure.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.1,
            standoff=10,
            startstandoff=10,
            arrowwidth=2.6 if marked else 1.1,
            arrowcolor=color,
            text="",
        )
        totals: dict[str, float] = {}
        for r in rows:
            totals[r.currency] = totals.get(r.currency, 0) + r.amount_minor / minor_units(
                r.currency
            )
        total = ", ".join(f"{value:,.2f} {code}" for code, value in sorted(totals.items()))
        latest = max(r.timestamp for r in rows)
        hover_x.append(x0 + 0.55 * (x1 - x0))
        hover_y.append(y0 + 0.55 * (y1 - y0))
        hover_text.append(
            f"{source} to {destination}<br>{len(rows)} transfer(s), {total}<br>"
            f"latest {latest:%Y-%m-%d %H:%M}" + (f"<br>{highlight_label}" if marked else "")
        )
        hover_color.append(color)
    figure.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            hovertext=hover_text,
            hoverinfo="text",
            marker={"size": 9, "color": hover_color, "symbol": "diamond", "opacity": 0.55},
            showlegend=False,
        )
    )
    nodes = list(graph.nodes)
    is_focus = [n in focus for n in nodes]
    figure.add_trace(
        go.Scatter(
            x=[position[n][0] for n in nodes],
            y=[position[n][1] for n in nodes],
            mode="markers+text",
            text=[n if f or len(nodes) <= 30 else "" for n, f in zip(nodes, is_focus, strict=True)],
            textposition="top center",
            textfont={"size": 11},
            hovertext=nodes,
            hoverinfo="text",
            marker={
                "size": [18 if f else 11 for f in is_focus],
                "color": [BLUE if f else "#ffffff" for f in is_focus],
                "line": {"color": BLUE, "width": 2},
            },
            showlegend=False,
        )
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return _style(figure, height=460)


def timeline(rows: pd.DataFrame, account: str, highlight: str | None) -> go.Figure:
    figure = go.Figure()
    for direction, color, symbol, label in (
        ("in", BLUE, "circle", "money in"),
        ("out", ORANGE, "square", "money out"),
    ):
        part = rows[rows["direction"] == direction]
        figure.add_trace(
            go.Scatter(
                x=part["timestamp"],
                y=part["signed_amount"],
                mode="markers",
                name=label,
                marker={
                    "color": color,
                    "symbol": symbol,
                    "size": 9,
                    "line": {
                        "color": "#111111",
                        "width": [2.5 if t == highlight else 0 for t in part["transaction_id"]],
                    },
                },
                customdata=part[["counterparty", "transaction_id", "currency"]],
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:,.2f} %{customdata[2]}<br>"
                "%{customdata[0]} (%{customdata[1]})<extra></extra>",
            )
        )
    currencies = sorted(rows["currency"].unique())
    unit = currencies[0] if len(currencies) == 1 else "mixed currencies, not comparable"
    figure.update_yaxes(
        title=f"{unit} (in above zero, out below)", zeroline=True, zerolinecolor=MUTED
    )
    return _style(figure, height=320, title={"text": f"Account {account}", "font": {"size": 14}})


def pr_curves(models: dict) -> go.Figure:
    figure = go.Figure()
    for name, entry in models.items():
        points = entry["test"]["pr_curve"]
        figure.add_trace(
            go.Scatter(
                x=[p["recall"] for p in points],
                y=[p["precision"] for p in points],
                mode="lines",
                name=f"{name} (AP {entry['test']['average_precision']:.3f})",
                line={"color": SERIES[name], "width": 2, "shape": "hv"},
            )
        )
    figure.update_xaxes(title="Recall", range=[0, 1])
    figure.update_yaxes(title="Precision", range=[0, 1.02])
    return _style(figure)


def top_k(models: dict, measure: str) -> go.Figure:
    figure = go.Figure()
    for name, entry in models.items():
        rows = entry["test"]["top_k_per_period"]
        figure.add_trace(
            go.Bar(
                x=[f"K={r['k']}" for r in rows],
                y=[r[measure] for r in rows],
                name=name,
                marker={"color": SERIES[name], "cornerradius": 4},
                hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>",
            )
        )
    figure.update_yaxes(title=measure.capitalize(), range=[0, 1])
    return _style(figure, height=320, barmode="group", bargap=0.35, bargroupgap=0.08)


def calibration(models: dict) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="perfect calibration",
            line={"color": MUTED, "dash": "dot", "width": 1},
        )
    )
    for name, entry in models.items():
        bins = entry["test"]["calibration"]
        figure.add_trace(
            go.Scatter(
                x=[b["mean_predicted"] for b in bins],
                y=[b["observed_rate"] for b in bins],
                mode="lines+markers",
                name=name,
                line={"color": SERIES[name], "width": 2},
                marker={"size": 8},
                customdata=[b["count"] for b in bins],
                hovertemplate="predicted %{x:.3f}<br>observed %{y:.3f}<br>"
                "%{customdata} events<extra>" + name + "</extra>",
            )
        )
    figure.update_xaxes(title="Mean predicted probability", range=[0, 1])
    figure.update_yaxes(title="Observed suspicious share", range=[0, 1.02])
    return _style(figure)
