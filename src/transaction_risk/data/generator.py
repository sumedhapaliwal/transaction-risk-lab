"""Deterministic synthetic payment-event generator.

The generator mixes routine activity (payroll, bills, household transfers, shopping, merchant
settlement) with legitimate patterns that look like laundering motifs (group collections, family
splits, friends settling up in a loop) and with injected suspicious sequences. Account identifiers
carry no role information and suspicious participants come from the same population as everyone
else.

Outputs three separate tables:

* transactions - what a monitoring system would observe;
* outcomes     - labels and the time at which each label becomes available;
* truth        - generator-only pattern and episode identifiers, for evaluation only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .contracts import validate_outcomes, validate_transactions

SECONDS_PER_DAY = 86_400
SUSPICIOUS_PATTERNS = ("gather_scatter", "scatter_gather", "cycle", "chain")


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 7
    days: int = 90
    start: str = "2025-01-01"
    people: int = 900
    merchants: int = 80
    employers: int = 25
    billers: int = 20
    shopping_events: int = 6000
    peer_events: int = 2500
    group_collections: int = 140
    family_splits: int = 90
    settle_up_loops: int = 90
    suspicious_episodes: int = 96
    label_delay_min_days: float = 1.0
    label_delay_max_days: float = 7.0

    @property
    def dataset_id(self) -> str:
        return f"synthetic-v1-seed{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


class _Builder:
    def __init__(self, config: GeneratorConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        total = config.people + config.merchants + config.employers + config.billers
        ids = [f"AC{n:06d}" for n in self.rng.permutation(total * 3)[:total]]
        a = config.people
        b = a + config.merchants
        c = b + config.employers
        self.people = ids[:a]
        self.merchants = ids[a:b]
        self.employers = ids[b:c]
        self.billers = ids[c:]
        # A share of people only becomes active part-way through the period.
        self.joined = {p: 0.0 for p in self.people}
        for p in self.rng.choice(self.people, size=config.people // 8, replace=False):
            self.joined[str(p)] = float(self.rng.uniform(5, config.days - 10))
        self.rows: list[tuple] = []
        self.episode = 0

    # -- primitives -----------------------------------------------------
    def amount(self, median: float, sigma: float = 0.8) -> int:
        value = float(self.rng.lognormal(np.log(median), sigma))
        return max(100, int(round(value * 100)))

    def moment(self, day: float) -> float:
        """Seconds from start for a time of day drawn from a daytime-weighted distribution."""
        hour = float(np.clip(self.rng.normal(14, 4.5), 0, 23.98))
        return int(day) * SECONDS_PER_DAY + int(hour * 3600)

    def follow(self, after: float, max_hours: float) -> float:
        """A daytime-weighted moment after ``after``, about ``max_hours`` later at most.

        Follow-on transfers, legitimate or not, use this so that time of day does not mark them.
        """
        target = after + self.rng.uniform(0.5, max_hours) * 3600
        candidate = self.moment(target // SECONDS_PER_DAY)
        if candidate <= after:
            candidate = self.moment(target // SECONDS_PER_DAY + 1)
        return candidate

    def pick(self, pool: list[str]) -> str:
        return pool[int(self.rng.integers(len(pool)))]

    def persons(self, n: int, day: float) -> list[str]:
        chosen: list[str] = []
        while len(chosen) < n:
            p = self.pick(self.people)
            if p not in chosen and self.joined[p] <= day:
                chosen.append(p)
        return chosen

    def kind(self, choices: tuple[str, ...], p: tuple[float, ...]) -> str:
        return str(self.rng.choice(choices, p=p))

    def peer_kind(self) -> str:
        return self.kind(("instant", "ach", "wire"), (0.70, 0.22, 0.08))

    def moved_kind(self) -> str:
        return self.kind(("instant", "ach", "wire"), (0.55, 0.25, 0.20))

    def emit(self, src, dst, t, amount, payment, pattern, episode="", label=0):
        if src == dst or t >= self.cfg.days * SECONDS_PER_DAY:
            return
        self.rows.append((src, dst, int(t), int(amount), payment, pattern, episode, label))

    def new_episode(self, prefix: str) -> str:
        self.episode += 1
        return f"{prefix}-{self.episode:05d}"

    # -- legitimate activity ---------------------------------------------
    def payroll(self):
        for i, person in enumerate(self.people):
            if self.rng.random() > 0.66:
                continue
            employer = self.employers[i % len(self.employers)]
            salary = self.amount(1800, 0.45)
            first = 2 + (i % len(self.employers)) % 14
            for day in range(first, self.cfg.days, 14):
                if self.joined[person] <= day:
                    t = day * SECONDS_PER_DAY + 8 * 3600 + (i % len(self.employers)) * 60
                    pay = int(salary * self.rng.uniform(0.97, 1.03))
                    self.emit(employer, person, t, pay, "ach", "payroll")

    def bills(self):
        for person in self.people:
            for _ in range(2):
                biller = self.pick(self.billers)
                base = self.amount(90, 0.7)
                offset = int(self.rng.integers(0, 30))
                for day in range(offset, self.cfg.days, 30):
                    if self.joined[person] <= day:
                        value = int(base * self.rng.uniform(0.9, 1.1))
                        self.emit(person, biller, self.moment(day), value, "ach", "bill")

    def households(self):
        order = list(self.rng.permutation(self.people))
        for i in range(0, len(order) - 1, 3):
            a, b = str(order[i]), str(order[i + 1])
            for _ in range(int(self.rng.poisson(8))):
                day = float(self.rng.uniform(max(self.joined[a], self.joined[b]), self.cfg.days))
                src, dst = (a, b) if self.rng.random() < 0.6 else (b, a)
                self.emit(
                    src, dst, self.moment(day), self.amount(120), self.peer_kind(), "household"
                )

    def shopping(self):
        for _ in range(self.cfg.shopping_events):
            day = float(self.rng.uniform(0, self.cfg.days))
            (person,) = self.persons(1, day)
            self.emit(
                person, self.pick(self.merchants), self.moment(day), self.amount(45), "card", "shop"
            )

    def peers(self):
        for _ in range(self.cfg.peer_events):
            day = float(self.rng.uniform(0, self.cfg.days))
            a, b = self.persons(2, day)
            self.emit(a, b, self.moment(day), self.amount(150, 1.1), self.peer_kind(), "peer")

    def settlement(self):
        suppliers = self.merchants[: len(self.merchants) // 8]
        for i, merchant in enumerate(self.merchants):
            for day in range(i % 7, self.cfg.days, 7):
                kind = "wire" if self.rng.random() < 0.4 else "ach"
                self.emit(
                    merchant,
                    self.pick(suppliers),
                    self.moment(day),
                    self.amount(1500),
                    kind,
                    "settlement",
                )

    def group_collections(self):
        """Friends pay an organiser who then pays a venue: a benign gather-then-forward."""
        for _ in range(self.cfg.group_collections):
            day = float(self.rng.uniform(0, self.cfg.days - 4))
            size = int(self.rng.integers(3, 7))
            organiser, *friends = self.persons(size + 1, day)
            episode = self.new_episode("legit-group")
            share = self.amount(140)
            total, last = 0, 0
            for friend in friends:
                t = self.moment(day + self.rng.uniform(0, 2))
                value = int(share * self.rng.uniform(0.9, 1.1))
                total, last = total + value, max(last, t)
                self.emit(
                    friend, organiser, t, value, self.peer_kind(), "group_collection", episode
                )
            venue = (
                self.pick(self.merchants) if self.rng.random() < 0.7 else self.persons(1, day)[0]
            )
            t = self.follow(last, 36)
            self.emit(organiser, venue, t, total, self.moved_kind(), "group_collection", episode)

    def family_splits(self):
        """One account funds several others who spend onwards: a benign scatter."""
        for _ in range(self.cfg.family_splits):
            day = float(self.rng.uniform(0, self.cfg.days - 4))
            payer, *others = self.persons(int(self.rng.integers(4, 7)), day)
            episode = self.new_episode("legit-split")
            merchant = self.pick(self.merchants)
            for other in others:
                t = self.moment(day)
                value = self.amount(300)
                self.emit(payer, other, t, value, self.peer_kind(), "family_split", episode)
                if self.rng.random() < 0.6:
                    later = self.follow(t, 60)
                    self.emit(other, merchant, later, value, "card", "family_split", episode)

    def settle_up_loops(self):
        """Friends settling debts around a circle: a benign cycle."""
        for _ in range(self.cfg.settle_up_loops):
            day = float(self.rng.uniform(0, self.cfg.days - 6))
            members = self.persons(int(self.rng.integers(3, 5)), day)
            episode = self.new_episode("legit-loop")
            t = self.moment(day)
            value = self.amount(200)
            for i, src in enumerate(members):
                dst = members[(i + 1) % len(members)]
                value = int(value * self.rng.uniform(0.8, 1.15))
                self.emit(src, dst, t, value, self.peer_kind(), "settle_up", episode)
                t = self.follow(t, 40)

    # -- suspicious sequences --------------------------------------------
    def suspicious(self):
        for n in range(self.cfg.suspicious_episodes):
            pattern = SUSPICIOUS_PATTERNS[n % len(SUSPICIOUS_PATTERNS)]
            # Spread episodes across the whole period so every split receives some.
            day = (
                (n + float(self.rng.random())) * (self.cfg.days - 5) / self.cfg.suspicious_episodes
            )
            episode = self.new_episode("susp")
            getattr(self, f"_{pattern}")(day, episode)

    def _move(self, src, dst, t, value, pattern, episode):
        self.emit(src, dst, t, value, self.moved_kind(), pattern, episode, 1)

    def _gather_scatter(self, day, episode):
        n_in = int(self.rng.integers(3, 7))
        n_out = int(self.rng.integers(1, 4))
        collector, *rest = self.persons(1 + n_in + n_out, day)
        total, last = 0, 0
        for src in rest[:n_in]:
            t = self.moment(day + self.rng.uniform(0, 1.5))
            value = self.amount(350)
            total, last = total + value, max(last, t)
            self._move(src, collector, t, value, "gather_scatter", episode)
        for dst in rest[n_in:]:
            share = int(total / n_out * self.rng.uniform(0.85, 0.98))
            self._move(collector, dst, self.follow(last, 24), share, "gather_scatter", episode)

    def _scatter_gather(self, day, episode):
        k = int(self.rng.integers(3, 6))
        origin, sink, *mules = self.persons(k + 2, day)
        t = self.moment(day)
        for mule in mules:
            sent = self.follow(t, 12)
            value = self.amount(400)
            self._move(origin, mule, sent, value, "scatter_gather", episode)
            forwarded = int(value * self.rng.uniform(0.9, 0.99))
            self._move(mule, sink, self.follow(sent, 24), forwarded, "scatter_gather", episode)

    def _path(self, members, day, episode, pattern):
        t = self.moment(day)
        value = self.amount(700)
        for src, dst in members:
            self._move(src, dst, t, value, pattern, episode)
            value = int(value * self.rng.uniform(0.92, 0.99))
            t = self.follow(t, 24)

    def _cycle(self, day, episode):
        members = self.persons(int(self.rng.integers(3, 6)), day)
        pairs = list(zip(members, members[1:] + members[:1], strict=True))
        self._path(pairs, day, episode, "cycle")

    def _chain(self, day, episode):
        members = self.persons(int(self.rng.integers(4, 7)), day)
        self._path(list(zip(members, members[1:], strict=False)), day, episode, "chain")


def generate(config: GeneratorConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (transactions, outcomes, truth). Identical configs give identical tables."""
    b = _Builder(config)
    for step in (
        b.payroll,
        b.bills,
        b.households,
        b.shopping,
        b.peers,
        b.settlement,
        b.group_collections,
        b.family_splits,
        b.settle_up_loops,
        b.suspicious,
    ):
        step()
    raw = pd.DataFrame(
        b.rows,
        columns=["src", "dst", "offset", "amount", "payment", "pattern", "episode", "label"],
    )
    # Break same-second ties randomly so that the identifier order carries no role information.
    raw["tiebreak"] = b.rng.permutation(len(raw))
    raw = raw.sort_values(["offset", "tiebreak"]).reset_index(drop=True)
    ids = [f"TX{i:07d}" for i in range(len(raw))]
    stamps = pd.Timestamp(config.start, tz="UTC") + pd.to_timedelta(raw["offset"], unit="s")
    transactions = pd.DataFrame(
        {
            "transaction_id": ids,
            "source_account": raw["src"],
            "destination_account": raw["dst"],
            "timestamp": stamps,
            "amount_minor": raw["amount"].astype("int64"),
            "currency": "USD",
            "payment_type": raw["payment"],
            "dataset_id": config.dataset_id,
        }
    )
    delay = b.rng.uniform(config.label_delay_min_days, config.label_delay_max_days, len(raw))
    outcomes = pd.DataFrame(
        {
            "transaction_id": ids,
            "is_suspicious": raw["label"].astype("int64"),
            "label_available_at": stamps + pd.to_timedelta(np.round(delay * SECONDS_PER_DAY), "s"),
        }
    )
    truth = pd.DataFrame(
        {"transaction_id": ids, "pattern": raw["pattern"], "episode_id": raw["episode"]}
    )
    return validate_transactions(transactions), validate_outcomes(outcomes), truth
