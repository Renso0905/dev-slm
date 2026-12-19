"""Packed windows use one plan per independent row. A cached prefill carries unfinished spans."""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from dev_slm.memory.library import Scope
from dev_slm.model.recursive import RecursiveKVCache

from .contexts import Bank, Event, Evidence
from .relational import RelationalLiquid


@dataclass(frozen=True)
class Row:
    scope: Scope
    events: tuple[Event, ...]
    prefix: int = 0

    def __post_init__(self):
        previous = 0
        revisions = {}
        seen = set()
        for e in self.events:
            if (
                e.start < previous
                or e.uid in seen
                or revisions.setdefault(e.source, e.revision) != e.revision
                or e.revision < 1
            ):
                raise ValueError("Overlapping, duplicate or stale observations")
            seen.add(e.uid)
            previous = e.end

    def completed(self):
        if not self.prefix:
            return self.events
        prefix = [e for e in self.events if e.end <= self.prefix]
        leading = ()
        if prefix:
            leading = (Event("prefix/" + prefix[-1].uid, 0, self.prefix),)
        return leading + tuple(e for e in self.events if e.start >= self.prefix)


@dataclass(frozen=True)
class Cursor:
    row: Row
    bank: Bank
    h: torch.Tensor
    offset: int = 0
    pending: tuple = ()


@dataclass
class EventCache(RecursiveKVCache):
    cursors: tuple = ()
    routing_ids: torch.Tensor | None = None

    def expand_batch(self, batch_size):
        if len(self.cursors) != 1:
            raise ValueError("Expected one prompt")
        c = self.cursors[0]
        if c.pending or any(e.end > c.offset for e in c.row.completed()):
            raise ValueError("Finish observations before forking answer choices")
        ids = self.routing_ids.expand(batch_size, -1) if self.routing_ids is not None else None
        return EventCache(**vars(super().expand_batch(batch_size)), cursors=self.cursors * batch_size, routing_ids=ids)


def cue_key(model, ids):
    # Encode in isolation so bidirectional prompt features cannot contain the outcome.
    if not ids:
        return None
    with torch.autocast(model.cell.P.weight.device.type, enabled=False):
        tokens = torch.tensor([ids], device=model.cell.P.weight.device)
        key = model.cell.P(model.forward_prelude_hidden(tokens).float().mean(1))[0]
        if model.design is None:
            key = key.detach()
        return F.normalize(key, dim=0) if key.norm() > 1e-8 else None


def pool(cell, features, key):
    """Weight completed observations by recency and relevance to the isolated visible cue."""
    if not cell.design or not cell.design.cue_pool:
        return features.mean(0)
    with torch.autocast(features.device.type, enabled=False):
        values = features.float()
        # Fixed recency bias, shared P, and no derived labels or new parameters.
        scores = torch.linspace(-2.0, 0.0, len(values), device=values.device)
        if key is not None:
            scores = scores + F.normalize(cell.P(values), dim=-1) @ key
        return scores.softmax(0) @ values


def evidence(cell, event, features, cue, key):
    address = cell.address(features, event.subject, event.action_span) if cell.matrix else None
    return Evidence(event, pool(cell, features, key), cue, key, address)


def scan(model, raw, ids, cursors):
    cell = model.cell
    batch, width = ids.shape
    streams, states, ends, banks = [], [], [], []
    pending = []
    for i, c in enumerate(cursors):
        finish = c.offset + width
        if finish < c.row.prefix:
            raise ValueError("Prefill must close the bidirectional prefix")
        bank = c.bank.fork()
        banks.append(bank)
        states.append([c.h])
        ends.append([])
        stream = []
        partial = ()
        for e in c.row.completed():
            if e.end <= c.offset or e.start >= finish:
                continue
            begin = max(0, e.start - c.offset)
            end = min(width, e.end - c.offset)
            features = raw[i, begin:end].float()
            tokens = ids[i, begin:end]
            if e.start < c.offset:
                old, old_ids = c.pending
                features = torch.cat((old, features))
                tokens = torch.cat((old_ids, tokens))
            if cell.arm == "BACA" and cell.design and c.offset < e.cue_end <= finish and e.cue_end < e.end:
                # The cue may end in an earlier prefill chunk than its consequence.
                # Emit a read here, without incrementing any clock or editing a slot.
                cue_ids = tokens[: e.cue_end - e.start]
                cue = tuple(cue_ids[cue_ids >= 16].tolist())
                if cue:
                    stream.append((e.cue_end - c.offset - 1, None, None, cue))
            if e.end > finish:
                partial = features, tokens
                break
            valid = tokens >= 16
            if not valid.any():
                continue
            if e.end == c.row.prefix:
                # Pool only complete observations, excluding any intervening draft.
                valid.zero_()
                for original in c.row.events:
                    if original.end <= e.end:
                        valid[original.start : original.end] = True
                valid &= tokens >= 16
                if not valid.any():
                    continue
            cue_ids = tokens[: e.cue_end - e.start] if e.cue_end else tokens[:0]
            cue = tuple((cue_ids[cue_ids >= 16] if cell.design else cue_ids).tolist())
            stream.append((end - 1, e, features[valid], cue))
        pending.append(partial)
        streams.append(stream)

    keys = {}
    for ordinal in range(max(map(len, streams), default=0)):
        active = [i for i in range(batch) if ordinal < len(streams[i])]
        if cell.arm != "BACA":
            events = [streams[i][ordinal] for i in active]
            dt = [e.dt for _, e, _, _ in events]
            step = cell(
                torch.stack([pool(cell, x, None) for _, _, x, _ in events]),
                torch.stack([states[i][-1] for i in active]),
                dt=dt,
            )
            for j, i in enumerate(active):
                states[i].append(step.h[j])
                ends[i].append(events[j][0])
                banks[i].cursor += 1
        else:
            for i in active:
                position, e, x, cue = streams[i][ordinal]
                if cue not in keys:
                    keys[cue] = cue_key(model, cue)
                key = keys[cue]
                if e is None:
                    _, preview = banks[i].read(key, soft=cell.design.soft_read)
                    if preview is None:
                        continue
                    states[i].append(preview)
                else:
                    states[i].append(banks[i].observe(cell, evidence(cell, e, x, cue, key)))
                ends[i].append(position)

    outputs, updated = [], []
    for i, c in enumerate(cursors):
        positions = torch.tensor(ends[i], device=raw.device, dtype=torch.long)
        index = torch.searchsorted(positions, torch.arange(width, device=raw.device), right=True)
        values = torch.stack(states[i])
        # V3 queries the selected slot anew at each token and loop.
        outputs.append((values if isinstance(cell, RelationalLiquid) else cell.residual(values))[index])
        updated.append(replace(c, bank=banks[i], h=states[i][-1], offset=c.offset + width, pending=pending[i]))
    return torch.stack(outputs), tuple(updated)
