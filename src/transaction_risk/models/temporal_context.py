"""Past-only neighbourhoods around a transaction, for graph models.

For a target event at time ``t`` the context holds earlier transfers touching its two accounts and,
one step further out, their counterparties. Every context event has a timestamp strictly before
``t``: events at the same time as the target, later events and the target itself are never
included. The index holds no labels, so none can reach a model through its context.

Repeated transfers between the same two accounts stay separate edges.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..data.contracts import validate_transactions


@dataclass(frozen=True)
class NeighbourConfig:
    first_hop: int = 16  # most recent events per account and direction
    second_hop: int = 4  # the same, for each counterparty found in the first step
    max_second_hop_accounts: int = 32
    window_days: int = 7

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Context:
    """Events (positions in the index) and the accounts they connect.

    ``accounts[0]`` is the target's source and ``accounts[1]`` its destination (the same value
    twice for a self-transfer is stored once, with both roles at position 0).
    """

    events: np.ndarray
    accounts: np.ndarray
    edges: np.ndarray  # shape (2, len(events)): payer and payee as positions in ``accounts``


class EventIndex:
    """Events in (timestamp, transaction_id) order with per-account lists for lookups."""

    def __init__(self, transactions: pd.DataFrame):
        self.frame = validate_transactions(transactions)
        self.seconds = (
            self.frame["timestamp"].dt.as_unit("s").astype("int64").to_numpy(dtype=np.int64)
        )
        names = pd.concat(
            [self.frame["source_account"], self.frame["destination_account"]], ignore_index=True
        )
        codes, _ = pd.factorize(names)
        n = len(self.frame)
        self.source = codes[:n]
        self.destination = codes[n:]
        self.position = dict(zip(self.frame["transaction_id"], range(n), strict=True))
        self._out: defaultdict[int, list[int]] = defaultdict(list)
        self._in: defaultdict[int, list[int]] = defaultdict(list)
        for i, (s, d) in enumerate(
            zip(self.source.tolist(), self.destination.tolist(), strict=True)
        ):
            self._out[s].append(i)
            self._in[d].append(i)

    def __len__(self) -> int:
        return len(self.frame)

    def _recent(self, account: int, before: int, since: int, limit: int) -> list[int]:
        """The last ``limit`` events per direction with position < ``before`` and time >= since."""
        found: list[int] = []
        for table in (self._out, self._in):
            positions = table.get(account)
            if not positions:
                continue
            end = bisect_left(positions, before)
            for i in range(end - 1, max(end - 1 - limit, -1), -1):
                if self.seconds[positions[i]] < since:
                    break
                found.append(positions[i])
        return found

    def context(self, target: int, config: NeighbourConfig) -> Context:
        now = int(self.seconds[target])
        # First position that is not strictly earlier than the target.
        before = int(np.searchsorted(self.seconds, now, side="left"))
        since = now - config.window_days * 86_400
        ends = [int(self.source[target]), int(self.destination[target])]

        events: set[int] = set()
        for account in dict.fromkeys(ends):
            events.update(self._recent(account, before, since, config.first_hop))

        # Counterparties, most recently seen first.
        neighbours: dict[int, None] = {}
        for i in sorted(events, reverse=True):
            for account in (int(self.source[i]), int(self.destination[i])):
                if account not in ends:
                    neighbours.setdefault(account)
        for account in list(neighbours)[: config.max_second_hop_accounts]:
            events.update(self._recent(account, before, since, config.second_hop))

        chosen = np.fromiter(sorted(events), dtype=np.int64, count=len(events))
        accounts: dict[int, int] = {}
        for account in ends:
            accounts.setdefault(account, len(accounts))
        edges = np.zeros((2, len(chosen)), dtype=np.int64)
        for column, i in enumerate(chosen.tolist()):
            for row, account in enumerate((int(self.source[i]), int(self.destination[i]))):
                edges[row, column] = accounts.setdefault(account, len(accounts))
        return Context(chosen, np.fromiter(accounts, dtype=np.int64), edges)
