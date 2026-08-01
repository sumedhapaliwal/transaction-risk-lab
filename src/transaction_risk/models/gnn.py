"""Directed message passing over past-only transaction neighbourhoods (PyTorch Geometric).

An adaptation of ideas from IBM's Multi-GNN, not a reproduction of it: messages pass along and
against edge direction with separate weights, the two target accounts are marked (ego IDs), and
repeated transfers stay separate edges. There are no port numbers and no edge-state updates, and
the neighbourhoods are time-limited samples rather than whole-graph snapshots.

The network sees raw transfer attributes (amount, time, payment type, currency) and the structure
around the two accounts. It does not see the engineered features of the boosted-tree models, any
account identifier, or any label of a context event.

Requires the optional ``graph`` dependencies.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GINEConv

from ..data.contracts import CURRENCIES, PAYMENT_TYPES, minor_units
from ..evaluation.metrics import average_precision
from .temporal_context import Context, EventIndex, NeighbourConfig

NODE_DIM = 4
EDGE_DIM = 3 + len(PAYMENT_TYPES) + len(CURRENCIES)
TARGET_INPUTS = (
    "amount",
    "hour_sin",
    "hour_cos",
    *(f"weekday_{i}" for i in range(7)),
    *(f"payment_{p}" for p in PAYMENT_TYPES),
    *(f"currency_{c}" for c in CURRENCIES),
    "source_has_context",
    "destination_has_context",
)


@dataclass(frozen=True)
class GnnConfig:
    """One predeclared setting. The only choice made on validation data is the epoch."""

    hidden: int = 32
    layers: int = 2
    learning_rate: float = 0.003
    weight_decay: float = 0.0001
    batch_size: int = 256
    max_epochs: int = 15
    patience: int = 4
    positive_weight: float = 5.0
    seed: int = 7
    threads: int = 2
    neighbours: NeighbourConfig = field(default_factory=NeighbourConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(raw: dict) -> GnnConfig:
        return GnnConfig(**{**raw, "neighbours": NeighbourConfig(**raw["neighbours"])})


class _Network(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()

        def convolution() -> GINEConv:
            inner = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            return GINEConv(inner, edge_dim=EDGE_DIM)

        self.encode = nn.Linear(NODE_DIM, hidden)
        self.along = nn.ModuleList(convolution() for _ in range(layers))
        self.against = nn.ModuleList(convolution() for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + len(TARGET_INPUTS), 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        edges, attributes = batch["edge_index"], batch["edge_attr"]
        state = torch.relu(self.encode(batch["x"]))
        for along, against, norm in zip(self.along, self.against, self.norms, strict=True):
            message = along(state, edges, attributes) + against(state, edges.flip(0), attributes)
            state = torch.relu(norm(message))
        joined = torch.cat(
            [state[batch["source"]], state[batch["destination"]], batch["target"]], 1
        )
        return self.head(joined).squeeze(-1)


class _Encoder:
    """Turns event positions and their contexts into tensors."""

    def __init__(self, index: EventIndex, mean: float, std: float):
        frame = index.frame
        units = frame["currency"].map(minor_units).to_numpy(dtype=np.float64)
        log_amount = np.log1p(frame["amount_minor"].to_numpy(dtype=np.float64) / units)
        self.index = index
        self.amount = ((log_amount - mean) / std).astype(np.float32)
        self.payment = frame["payment_type"].map(PAYMENT_TYPES.index).to_numpy(dtype=np.int64)
        self.currency = frame["currency"].map(CURRENCIES.index).to_numpy(dtype=np.int64)
        self.hour = frame["timestamp"].dt.hour.to_numpy()
        self.weekday = frame["timestamp"].dt.day_of_week.to_numpy()

    def batch(self, targets: Sequence[int], contexts: Sequence[Context]) -> dict:
        sizes = np.array([len(c.accounts) for c in contexts])
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        counts = np.array([len(c.events) for c in contexts])
        events = np.concatenate([c.events for c in contexts])
        edges = np.concatenate(
            [c.edges + offset for c, offset in zip(contexts, offsets, strict=True)], axis=1
        )
        targets = np.asarray(targets)
        index = self.index
        # A self-transfer has one account holding both roles.
        source = offsets.copy()
        destination = offsets + (index.source[targets] != index.destination[targets])

        nodes = int(sizes.sum())
        x = np.zeros((nodes, NODE_DIM), dtype=np.float32)
        x[source, 0] = 1
        x[destination, 1] = 1
        x[:, 2] = np.log1p(np.bincount(edges[0], minlength=nodes))
        x[:, 3] = np.log1p(np.bincount(edges[1], minlength=nodes))

        rows = np.arange(len(events))
        owner = np.repeat(targets, counts)
        age_hours = (index.seconds[owner] - index.seconds[events]) / 3600.0
        attributes = np.zeros((len(events), EDGE_DIM), dtype=np.float32)
        attributes[:, 0] = self.amount[events]
        attributes[:, 1] = np.log1p(age_hours) / 5.0
        attributes[:, 2] = self.currency[events] == self.currency[owner]
        attributes[rows, 3 + self.payment[events]] = 1
        attributes[rows, 3 + len(PAYMENT_TYPES) + self.currency[events]] = 1

        k = len(targets)
        every = np.arange(k)
        target = np.zeros((k, len(TARGET_INPUTS)), dtype=np.float32)
        angle = 2 * np.pi * self.hour[targets] / 24
        target[:, 0] = self.amount[targets]
        target[:, 1] = np.sin(angle)
        target[:, 2] = np.cos(angle)
        target[every, 3 + self.weekday[targets]] = 1
        target[every, 10 + self.payment[targets]] = 1
        target[every, 10 + len(PAYMENT_TYPES) + self.currency[targets]] = 1
        target[:, -2] = (x[source, 2] + x[source, 3]) > 0
        target[:, -1] = (x[destination, 2] + x[destination, 3]) > 0

        return {
            "x": torch.from_numpy(x),
            "edge_index": torch.from_numpy(edges),
            "edge_attr": torch.from_numpy(attributes),
            "source": torch.from_numpy(source),
            "destination": torch.from_numpy(destination),
            "target": torch.from_numpy(target),
        }


def _prepare_torch(config: GnnConfig) -> None:
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)


@dataclass
class GnnModel:
    config: GnnConfig
    network: _Network
    mean: float
    std: float
    platt: tuple[float, float] | None
    version: str
    name: str = "gnn"
    feature_names: tuple[str, ...] = TARGET_INPUTS

    def score(self, index: EventIndex, targets: Sequence[int]) -> np.ndarray:
        """Uncalibrated scores for event positions in ``index``."""
        encoder = _Encoder(index, self.mean, self.std)
        self.network.eval()
        out = []
        size = self.config.batch_size
        with torch.no_grad():
            for start in range(0, len(targets), size):
                chunk = targets[start : start + size]
                contexts = [index.context(t, self.config.neighbours) for t in chunk]
                logits = self.network(encoder.batch(chunk, contexts))
                out.append(torch.sigmoid(logits).numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)

    def calibrated(self, raw: np.ndarray) -> np.ndarray | None:
        if self.platt is None:
            return None
        slope, intercept = self.platt
        p = np.clip(raw, 1e-7, 1 - 1e-7)
        return 1 / (1 + np.exp(-(slope * np.log(p / (1 - p)) + intercept)))

    def save(self, path: Path) -> None:
        torch.save(
            {
                "state": self.network.state_dict(),
                "config": self.config.to_dict(),
                "mean": self.mean,
                "std": self.std,
                "platt": None if self.platt is None else list(self.platt),
                "version": self.version,
            },
            path,
        )

    @staticmethod
    def load(path: Path) -> GnnModel:
        # weights_only refuses arbitrary objects, unlike a plain pickle load.
        payload = torch.load(path, weights_only=True)
        config = GnnConfig.from_dict(payload["config"])
        network = _Network(config.hidden, config.layers)
        network.load_state_dict(payload["state"])
        network.eval()
        platt = None if payload["platt"] is None else tuple(payload["platt"])
        return GnnModel(config, network, payload["mean"], payload["std"], platt, payload["version"])


def train_gnn_model(
    index: EventIndex,
    train_targets: Sequence[int],
    train_labels: np.ndarray,
    validation_targets: Sequence[int],
    validation_labels: np.ndarray,
    config: GnnConfig,
) -> tuple[GnnModel, list[dict]]:
    """Fit on the training targets; keep the epoch with the best validation average precision."""
    if len(set(np.asarray(train_labels).tolist())) < 2:
        raise ValueError("training data needs both classes")
    _prepare_torch(config)
    units = index.frame["currency"].map(minor_units).to_numpy(dtype=np.float64)
    log_amount = np.log1p(index.frame["amount_minor"].to_numpy(dtype=np.float64) / units)
    fitted = log_amount[np.asarray(train_targets)]
    mean, std = float(fitted.mean()), float(fitted.std()) or 1.0

    signature = json.dumps(
        {
            "config": config.to_dict(),
            "rows": hashlib.sha256(
                ",".join(index.frame["transaction_id"].iloc[list(train_targets)]).encode()
            ).hexdigest(),
        },
        sort_keys=True,
    )
    version = f"gnn-{hashlib.sha256(signature.encode()).hexdigest()[:10]}"
    network = _Network(config.hidden, config.layers)
    model = GnnModel(config, network, mean, std, None, version)
    encoder = _Encoder(index, mean, std)
    contexts = [index.context(t, config.neighbours) for t in train_targets]
    targets = np.asarray(train_targets)
    labels = torch.from_numpy(np.asarray(train_labels, dtype=np.float32))
    optimiser = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config.positive_weight))
    order = torch.Generator().manual_seed(config.seed)

    history: list[dict] = []
    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        network.train()
        total = 0.0
        for chunk in torch.randperm(len(targets), generator=order).split(config.batch_size):
            picked = chunk.numpy()
            batch = encoder.batch(targets[picked], [contexts[i] for i in picked])
            optimiser.zero_grad()
            loss = loss_function(network(batch), labels[chunk])
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach()) * len(picked)
        score = average_precision(validation_labels, model.score(index, list(validation_targets)))
        history.append(
            {
                "epoch": epoch,
                "training_loss": round(total / len(targets), 6),
                "validation_average_precision": score,
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        if score is not None and score > best_score:
            best_score, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise ValueError("no epoch could be scored on the validation window")
    network.load_state_dict(best_state)
    network.eval()
    return model, history


def measure_latency(model: GnnModel, index: EventIndex, events: int) -> dict:
    """Single-event neighbourhood sampling plus forward pass, with the index already built."""
    warmup = 20
    targets = range(max(0, len(index) - events - warmup), len(index))
    encoder = _Encoder(index, model.mean, model.std)
    model.network.eval()
    samples = []
    with torch.no_grad():
        for n, target in enumerate(targets):
            started = time.perf_counter()
            context = index.context(target, model.config.neighbours)
            model.network(encoder.batch([target], [context]))
            if n >= warmup:
                samples.append((time.perf_counter() - started) * 1000)
    return {
        "events": len(samples),
        "p50_ms": round(float(np.percentile(samples, 50)), 3) if samples else None,
        "p95_ms": round(float(np.percentile(samples, 95)), 3) if samples else None,
        "events_per_second": round(1000 / float(np.mean(samples)), 1) if samples else None,
    }
