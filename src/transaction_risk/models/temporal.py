"""A temporal graph model with per-account memory, after TGN (Rossi et al., 2020).

An adaptation, not a reproduction of the paper or its protocol:

* time is cut into fixed buckets (one hour by default). Every event in a bucket is scored from the
  memory and neighbour lists as they stood before the bucket; only then is the bucket added.
  Scores therefore do not depend on arrival order within a bucket, and may be up to one bucket
  stale;
* a message joins both accounts' memories, the transfer attributes, the time since the account's
  memory last changed and the direction. Messages for one account in a bucket are averaged and fed
  to a GRU cell;
* an embedding attends over the account's most recent neighbours, each with its memory, the
  transfer and the time elapsed;
* gradients reach the memory update as in TGN: a bucket's messages are applied, differentiably, at
  the start of the next bucket.

Labels are used only in the training loss, never in messages or memory. Replaying validation and
test history updates memory without using any label.

Requires the optional ``graph`` dependencies (PyTorch).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.contracts import validate_transactions
from ..evaluation.metrics import average_precision
from .encoding import ATTRIBUTE_INPUTS, attribute_matrix, fit_amount_scale

ATTRIBUTES = len(ATTRIBUTE_INPUTS)


@dataclass(frozen=True)
class TemporalConfig:
    memory: int = 32
    time_dim: int = 8
    neighbours: int = 10
    bucket_seconds: int = 3600
    learning_rate: float = 0.003
    weight_decay: float = 0.0001
    step_events: int = 200  # labelled events accumulated per optimiser step
    max_epochs: int = 8
    patience: int = 3
    positive_weight: float = 5.0
    seed: int = 7
    threads: int = 2
    # Ablations
    use_memory: bool = True
    use_time: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class Stream:
    """Events in time order, grouped into buckets, with their attributes."""

    def __init__(self, transactions: pd.DataFrame, mean: float, std: float, bucket_seconds: int):
        frame = validate_transactions(transactions)
        self.ids = frame["transaction_id"].to_numpy()
        seconds = frame["timestamp"].dt.as_unit("s").astype("int64").to_numpy(dtype=np.int64)
        self.seconds = seconds
        names = pd.concat(
            [frame["source_account"], frame["destination_account"]], ignore_index=True
        )
        codes, uniques = pd.factorize(names)
        self.accounts = len(uniques)
        self.account_names = [str(name) for name in uniques]
        self.source = codes[: len(frame)].astype(np.int64)
        self.destination = codes[len(frame) :].astype(np.int64)
        self.attributes = torch.from_numpy(attribute_matrix(frame, mean, std))
        bucket = seconds // bucket_seconds
        edges = np.flatnonzero(np.diff(bucket)) + 1
        self.buckets = list(
            zip(
                np.concatenate([[0], edges]).tolist(),
                np.concatenate([edges, [len(frame)]]).tolist(),
                strict=True,
            )
        )

    def __len__(self) -> int:
        return len(self.ids)

    def digest(self, events: int) -> str:
        """Identifies the first ``events`` events, including their content."""
        parts = hashlib.sha256()
        parts.update("\n".join(self.ids[:events]).encode())
        parts.update(self.seconds[:events].tobytes())
        parts.update(self.attributes[:events].numpy().tobytes())
        for side in (self.source, self.destination):
            parts.update("\n".join(self.account_names[i] for i in side[:events]).encode())
        return parts.hexdigest()


class Memory:
    """Everything the model carries from one bucket to the next. Start a new one per run."""

    def __init__(self, accounts: int, config: TemporalConfig):
        self.state = torch.zeros(accounts, config.memory)
        self.updated = np.zeros(accounts, dtype=np.int64)  # 0 = never
        self.recent = np.full((accounts, config.neighbours), -1, dtype=np.int64)  # event positions
        self.pending: tuple[int, int] | None = None  # bucket whose messages are not yet applied
        self.next_bucket = 0

    def snapshot(self, stream: Stream) -> dict:
        """A checkpoint tied to the accounts and the history it was built from."""
        events = 0 if self.next_bucket == 0 else stream.buckets[self.next_bucket - 1][1]
        return {
            "accounts": list(stream.account_names),
            "events": events,
            "digest": stream.digest(events),
            "state": self.state.clone(),
            "updated": torch.from_numpy(self.updated.copy()),
            "recent": torch.from_numpy(self.recent.copy()),
            "pending": None if self.pending is None else list(self.pending),
            "next_bucket": self.next_bucket,
        }

    @staticmethod
    def restore(payload: dict, stream: Stream) -> Memory:
        """Resume on ``stream``, which may have later events than the checkpoint's stream.

        Refused if the processed history differs, or if events were added to a bucket that had
        already been scored.
        """
        events, done = payload["events"], payload["next_bucket"]
        processed = (
            0 if done == 0 else (stream.buckets[done - 1][1] if done <= len(stream.buckets) else -1)
        )
        if processed != events or stream.digest(events) != payload["digest"]:
            raise ValueError("the checkpoint was made from a different history")
        code = {name: i for i, name in enumerate(stream.account_names)}
        # Accounts seen only after the checkpoint start empty; unprocessed ones may be absent.
        old = [i for i, name in enumerate(payload["accounts"]) if name in code]
        new = [code[payload["accounts"][i]] for i in old]
        state = payload["state"]
        memory = Memory.__new__(Memory)
        memory.state = torch.zeros(stream.accounts, state.shape[1])
        memory.state[new] = state[old]
        memory.updated = np.zeros(stream.accounts, dtype=np.int64)
        memory.updated[new] = payload["updated"].numpy()[old]
        recent = payload["recent"].numpy()
        memory.recent = np.full((stream.accounts, recent.shape[1]), -1, dtype=np.int64)
        memory.recent[new] = recent[old]
        memory.pending = None if payload["pending"] is None else tuple(payload["pending"])
        memory.next_bucket = done
        return memory


class _Network(nn.Module):
    def __init__(self, config: TemporalConfig):
        super().__init__()
        m, t = config.memory, config.time_dim
        self.config = config
        self.frequency = nn.Parameter(1.0 / 10 ** torch.linspace(0, 4, t))
        self.phase = nn.Parameter(torch.zeros(t))
        self.message = nn.Sequential(
            nn.Linear(2 * m + ATTRIBUTES + t + 1, m), nn.ReLU(), nn.Linear(m, m)
        )
        self.cell = nn.GRUCell(m, m)
        self.query = nn.Linear(m, m)
        self.key = nn.Linear(m + ATTRIBUTES + t + 1, m)
        self.value = nn.Linear(m + ATTRIBUTES + t + 1, m)
        self.merge = nn.Sequential(nn.Linear(2 * m + t + 1, m), nn.ReLU(), nn.Linear(m, m))
        self.head = nn.Sequential(
            nn.Linear(2 * m + ATTRIBUTES, 2 * m), nn.ReLU(), nn.Linear(2 * m, 1)
        )

    def time(self, seconds: torch.Tensor) -> torch.Tensor:
        """Encode elapsed seconds; zeros when time features are switched off."""
        hours = torch.log1p(seconds.clamp(min=0).float() / 3600.0).unsqueeze(-1)
        encoded = torch.cos(hours * self.frequency + self.phase)
        return encoded if self.config.use_time else torch.zeros_like(encoded)


def _apply_pending(network: _Network, stream: Stream, memory: Memory) -> torch.Tensor:
    """Memory including the previous bucket's messages (differentiable for those accounts)."""
    if memory.pending is None or not network.config.use_memory:
        return memory.state
    lo, hi = memory.pending
    source = torch.from_numpy(stream.source[lo:hi])
    destination = torch.from_numpy(stream.destination[lo:hi])
    accounts = torch.cat([source, destination])
    others = torch.cat([destination, source])
    seconds = np.tile(stream.seconds[lo:hi], 2)
    last = memory.updated[accounts.numpy()]
    elapsed = torch.from_numpy(np.where(last > 0, seconds - last, 0))
    direction = torch.cat([torch.ones(hi - lo), torch.zeros(hi - lo)]).unsqueeze(-1)
    attributes = stream.attributes[lo:hi].repeat(2, 1)
    messages = network.message(
        torch.cat(
            [
                memory.state[accounts],
                memory.state[others],
                attributes,
                network.time(elapsed),
                direction,
            ],
            dim=1,
        )
    )
    unique, inverse = torch.unique(accounts, return_inverse=True)
    totals = torch.zeros(len(unique), messages.shape[1]).index_add(0, inverse, messages)
    counts = torch.bincount(inverse, minlength=len(unique)).unsqueeze(-1)
    updated = network.cell(totals / counts, memory.state[unique])
    return memory.state.index_copy(0, unique, updated)


def _embed(
    network: _Network,
    stream: Stream,
    memory: Memory,
    state: torch.Tensor,
    accounts: np.ndarray,
    moments: np.ndarray,
) -> torch.Tensor:
    """Embeddings for ``accounts`` as seen at ``moments``, from earlier buckets only."""
    positions = memory.recent[accounts]  # (n, K)
    present = positions >= 0
    safe = np.where(present, positions, 0)
    owner = accounts[:, None]
    outgoing = stream.source[safe] == owner
    other = np.where(outgoing, stream.destination[safe], stream.source[safe])
    elapsed = torch.from_numpy(np.where(present, moments[:, None] - stream.seconds[safe], 0))
    inputs = torch.cat(
        [
            state[torch.from_numpy(other)],
            stream.attributes[torch.from_numpy(safe)],
            network.time(elapsed),
            torch.from_numpy(outgoing).float().unsqueeze(-1),
        ],
        dim=2,
    )
    own = state[torch.from_numpy(accounts)]
    keys, values = network.key(inputs), network.value(inputs)
    scores = (keys * network.query(own).unsqueeze(1)).sum(-1) / own.shape[1] ** 0.5
    mask = torch.from_numpy(present)
    weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1) * mask
    attended = (weights.unsqueeze(-1) * values).sum(1)
    last = memory.updated[accounts]
    since = torch.from_numpy(np.where(last > 0, moments - last, 0))
    seen = torch.from_numpy(present.sum(1)).float().unsqueeze(-1)
    return network.merge(torch.cat([own, attended, network.time(since), torch.log1p(seen)], dim=1))


def step(network: _Network, stream: Stream, memory: Memory) -> tuple[int, int, torch.Tensor]:
    """Score the next bucket from earlier history, then queue the bucket for memory.

    Returns (first position, end position, logits). Buckets must be consumed in order.
    """
    lo, hi = stream.buckets[memory.next_bucket]
    state = _apply_pending(network, stream, memory)
    if memory.pending is not None:  # record the previous bucket's activity times
        a, b = memory.pending
        touched = np.concatenate([stream.source[a:b], stream.destination[a:b]])
        np.maximum.at(memory.updated, touched, np.tile(stream.seconds[a:b], 2))
    moments = stream.seconds[lo:hi]
    source, destination = stream.source[lo:hi], stream.destination[lo:hi]
    embeddings = _embed(
        network,
        stream,
        memory,
        state,
        np.concatenate([source, destination]),
        np.tile(moments, 2),
    )
    n = hi - lo
    logits = network.head(
        torch.cat([embeddings[:n], embeddings[n:], stream.attributes[lo:hi]], dim=1)
    ).squeeze(-1)

    # Commit: the previous bucket's memory update, then this bucket's neighbour entries.
    memory.state = state.detach()
    for position in range(lo, hi):
        for account in {int(stream.source[position]), int(stream.destination[position])}:
            row = memory.recent[account]
            row[:-1] = row[1:]
            row[-1] = position
    memory.pending = (lo, hi)
    memory.next_bucket += 1
    return lo, hi, logits


@dataclass
class TemporalModel:
    config: TemporalConfig
    network: _Network
    mean: float
    std: float
    platt: tuple[float, float] | None
    version: str
    name: str = "temporal"
    feature_names: tuple[str, ...] = ATTRIBUTE_INPUTS

    def stream(self, transactions: pd.DataFrame) -> Stream:
        return Stream(transactions, self.mean, self.std, self.config.bucket_seconds)

    def score(
        self, stream: Stream, stop: int | None = None, memory: Memory | None = None
    ) -> np.ndarray:
        """Scores for events from the memory's position up to event ``stop``.

        A fresh memory is used unless one is given, so independent runs cannot share state. Events
        that are not scored are NaN.
        """
        memory = Memory(stream.accounts, self.config) if memory is None else memory
        stop = len(stream) if stop is None else stop
        out = np.full(len(stream), np.nan)
        self.network.eval()
        with torch.no_grad():
            while memory.next_bucket < len(stream.buckets):
                if stream.buckets[memory.next_bucket][0] >= stop:
                    break
                lo, hi, logits = step(self.network, stream, memory)
                out[lo:hi] = torch.sigmoid(logits).numpy()
        return out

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
    def load(path: Path) -> TemporalModel:
        payload = torch.load(path, weights_only=True)
        config = TemporalConfig(**payload["config"])
        network = _Network(config)
        network.load_state_dict(payload["state"])
        network.eval()
        platt = None if payload["platt"] is None else tuple(payload["platt"])
        return TemporalModel(
            config, network, payload["mean"], payload["std"], platt, payload["version"]
        )


def train_temporal_model(
    transactions: pd.DataFrame,
    labels: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    config: TemporalConfig,
) -> tuple[TemporalModel, list[dict]]:
    """Fit on events in ``train_mask``; keep the epoch with the best validation precision.

    ``labels`` and the masks are aligned with the transactions in (timestamp, ID) order. Labels
    outside the two masks are never read.
    """
    labels = np.asarray(labels)
    train_mask, validation_mask = np.array(train_mask), np.array(validation_mask)  # writable copies
    if len(set(labels[train_mask].tolist())) < 2:
        raise ValueError("training data needs both classes")
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)

    frame = validate_transactions(transactions)
    mean, std = fit_amount_scale(frame, np.flatnonzero(train_mask))
    stream = Stream(frame, mean, std, config.bucket_seconds)
    signature = json.dumps(
        {
            "config": config.to_dict(),
            "rows": hashlib.sha256(",".join(stream.ids[train_mask]).encode()).hexdigest(),
        },
        sort_keys=True,
    )
    version = f"temporal-{hashlib.sha256(signature.encode()).hexdigest()[:10]}"
    network = _Network(config)
    model = TemporalModel(config, network, mean, std, None, version)
    optimiser = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(config.positive_weight), reduction="sum"
    )
    targets = torch.from_numpy(np.where(train_mask, labels, 0).astype(np.float32))
    mask = torch.from_numpy(train_mask)
    last_train = int(np.flatnonzero(train_mask)[-1]) + 1
    last_validation = int(np.flatnonzero(validation_mask)[-1]) + 1

    history: list[dict] = []
    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        network.train()
        memory = Memory(stream.accounts, config)  # no state carries over between epochs
        total = count = 0
        waiting = 0
        optimiser.zero_grad()
        while (
            memory.next_bucket < len(stream.buckets)
            and stream.buckets[memory.next_bucket][0] < last_train
        ):
            lo, hi, logits = step(network, stream, memory)
            chosen = mask[lo:hi]
            if not chosen.any():
                continue
            loss = loss_function(logits[chosen], targets[lo:hi][chosen])
            (loss / config.step_events).backward()
            total += float(loss.detach())
            count += int(chosen.sum())
            waiting += int(chosen.sum())
            if waiting >= config.step_events:
                nn.utils.clip_grad_norm_(network.parameters(), 5.0)
                optimiser.step()
                optimiser.zero_grad()
                waiting = 0
        if waiting:
            optimiser.step()
            optimiser.zero_grad()

        scores = model.score(stream, stop=last_validation)
        validation = average_precision(labels[validation_mask], scores[validation_mask])
        history.append(
            {
                "epoch": epoch,
                "training_loss": round(total / max(count, 1), 6),
                "validation_average_precision": validation,
                "seconds": round(time.perf_counter() - started, 2),
            }
        )
        if validation is not None and validation > best_score:
            best_score, stale = validation, 0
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
