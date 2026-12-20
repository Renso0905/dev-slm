"""Bounded revision state for an individual subject in a single context."""

from dataclasses import dataclass

import torch

LIMIT = 4


@dataclass(frozen=True)
class Write:
    key: tuple
    outcome: bool | str
    x: torch.Tensor
    address: torch.Tensor
    dt: float


@dataclass(frozen=True)
class Record:
    confirmed: tuple[Write, ...] = ()
    pending: Write | None = None

    def update(self, item):
        """Commit corrections, defer isolated conflicts and discard contradicted proposals."""
        event = item.event
        latest = {w.key: w for w in self.confirmed}
        new = Write(event.key, event.outcome, item.x, item.address, event.dt)
        pending = self.pending
        if event.correction:
            latest[new.key] = new
            pending = None
        elif new.key not in latest:
            latest[new.key] = new
        elif latest[new.key].outcome == new.outcome:
            # Agreement on this subject cancels a possible spurious reversal.
            return Record(self.confirmed)
        elif pending is None or pending.key[2:] != new.key[2:]:
            return Record(self.confirmed, new)
        elif pending.key == new.key and pending.outcome != new.outcome:
            return Record(self.confirmed, new)
        else:
            latest[pending.key] = pending
            latest[new.key] = new
            pending = None
        confirmed = tuple(latest.values())[-LIMIT:]
        if pending and pending.key not in {w.key for w in confirmed}:
            pending = None
        return Record(confirmed, pending)

    def replay(self, cell, initial, code, intervention):
        """Only the original liquid cell writes the new state. No direct answer lookup."""
        state = torch.zeros_like(initial)
        for w in self.confirmed:
            state = cell(w.x, state, address=w.address, code=code, dt=w.dt, intervention=intervention).h
        return state
