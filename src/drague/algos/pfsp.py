"""Prioritized fictitious self-play: sample opponents the learner does not yet beat."""

from __future__ import annotations

import numpy as np


def prioritized_weights(win_rates, alpha: float = 1.0, uniform: float = 0.1) -> np.ndarray:
    """Probability of each opponent. `win_rates` is the learner's win rate against them.

    A win rate of 0 (never beaten) gets more mass than a win rate of 1. `uniform` keeps
    every checkpoint in the mix.
    """
    win_rates = np.asarray(win_rates, dtype=np.float64)
    if win_rates.size == 0:
        return win_rates
    weights = np.clip(1.0 - win_rates, 0.0, None) ** alpha
    if float(weights.sum()) <= 0.0:
        weights = np.ones_like(weights)
    weights = weights / weights.sum()
    weights = (1.0 - uniform) * weights + uniform / weights.size
    return weights


class CheckpointPool:
    """Past networks of one role and the *learner's* win rate against each.

    Snapshots come in through `offer`, once per update of the role. The pool keeps every
    `stride`-th offer; when it holds more than `cap` snapshots it drops every other one (the
    oldest and the newest stay) and doubles `stride`. So the pool always spans the whole run at
    even spacing with at most `cap` snapshots, whatever the budget. (Before 2026-12-06 it was a
    FIFO of the last `cap` saves, ~1.6M env steps at W = 128, half of them duplicates.)

    `add(..., protected=True)` stores an entry that is never thinned, e.g. a retired league
    exploiter. `tag` names the entries in logs (`<tag>_<id>`).
    """

    def __init__(self, cap: int = 32, tag: str = "checkpoint"):
        if cap < 2:
            raise ValueError("cap must be at least 2")
        self.cap = cap
        self.tag = tag
        self.entries: list[dict] = []
        self.stride = 1
        self.offers = 0
        self._next = 0

    def add(self, params, win_rate: float = 0.5, *, protected: bool = False, tag: str | None = None) -> dict:
        entry = {
            "id": self._next,
            "params": params,
            "win_rate": float(win_rate),
            "protected": bool(protected),
            "tag": tag or self.tag,
            "games": 0,
        }
        self._next += 1
        self.entries.append(entry)
        return entry

    def offer(self, params, win_rate: float = 0.5) -> dict | None:
        """Offer the latest snapshot; returns the stored entry, or None if this offer is skipped."""
        index = self.offers
        self.offers += 1
        if index % self.stride != 0:
            return None
        entry = self.add(params, win_rate)
        snapshots = self.snapshots()
        if len(snapshots) > self.cap:
            drop = {e["id"] for e in snapshots[1::2]}
            self.entries = [e for e in self.entries if e["id"] not in drop]
            self.stride *= 2
            if entry["id"] in drop:
                return None
        return entry

    def snapshots(self) -> list[dict]:
        return [e for e in self.entries if not e["protected"]]

    def sample(self, rng: np.random.Generator, alpha: float = 1.0, uniform: float = 0.1):
        if not self.entries:
            return None
        weights = prioritized_weights([e["win_rate"] for e in self.entries], alpha, uniform)
        index = int(rng.choice(len(self.entries), p=weights))
        return self.entries[index]

    def update_win(self, entry_id: int, win_rate: float, beta: float = 0.2) -> None:
        """Fold the learner's win rate in one match into the entry's running estimate."""
        for entry in self.entries:
            if entry["id"] == entry_id:
                entry["win_rate"] = (1.0 - beta) * entry["win_rate"] + beta * float(win_rate)
                entry["games"] += 1
                return

    def describe(self) -> dict:
        return {
            "snapshots": len(self.snapshots()),
            "protected": len(self.entries) - len(self.snapshots()),
            "stride": self.stride,
            "offers": self.offers,
            "games_per_entry": [e["games"] for e in self.entries],
        }
