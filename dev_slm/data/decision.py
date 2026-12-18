"""Audit only after packing. No coordinate, expected ID or support list enters retrieval."""

from collections import Counter
from functools import lru_cache

import torch

from dev_slm.data.development_sources import normalize
from dev_slm.data.events import prediction
from dev_slm.model.pointer import PointerCoda


@lru_cache(maxsize=1)
def _masker():
    with torch.random.fork_rng(devices=[]):
        return PointerCoda(1)


@torch.no_grad()
def masks(memory):
    if memory is None:
        return None
    return _masker().encode(memory, torch.zeros((*memory.unique_ep_ids.shape, 1)))


def inspect_event(batch, row, tok, ev, idx=0, src=None):
    memory = batch.memory
    b = batch.batch
    p = prediction(ev.start)
    n = len(ev.answer)
    j = p // 128
    valid = p >= 0 and p + n <= len(row.ids) + 4 and tuple(b.ntp_labels[idx, p : p + n]) == ev.answer
    cutoff = max(b.prefix_len or 0, j * 128)
    query = tok.decode(b.input_ids[idx, max(0, cutoff - 128) : cutoff].tolist())
    attempted = bool(row.allowed and cutoff and 0 <= j < 8 and 128 * j < len(row.ids) + 4)
    live = {}
    for rec in row.book.records:
        key = (rec.namespace, rec.key)
        if key not in live or rec.version > live[key].version:
            live[key] = rec
    records = {r.uid: r for r in live.values()}

    def pool(c):
        if not memory or not 0 <= c < 8:
            return set()
        found = set()
        for k in memory.chunk_tok_ep_idx[idx, c][memory.chunk_tok_valid[idx, c]].unique().tolist():
            world, edition, uid, doc, offset = batch.origins[k]
            rec = records.get(uid)
            if not rec or (world, edition, doc, offset) != (
                row.book.scope.world,
                row.book.scope.edition,
                rec.document,
                rec.offset,
            ):
                raise ValueError("Stale or foreign evidence")
            mask = memory.chunk_tok_valid[idx, c] & (memory.chunk_tok_ep_idx[idx, c] == k)
            ids = memory.unique_ep_ids.flatten()[memory.chunk_tok_flat_idx[idx, c][mask]].tolist()
            origins = memory.origins[idx, c][mask]
            if not (origins[:, 3] == rec.version).all():
                raise ValueError("Origin version mismatch")
            if ids == tok.encode(rec.text):
                found.add(uid)
        return found

    visible = pool(j)
    ok = bool(ev.support) and set(ev.support) <= visible
    copy = False
    if ok and valid and n <= 12 and ev.kind in ("name", "owner"):
        src = src if src is not None else masks(memory)
        k = idx * 8 + j
        for begin in torch.where(src.ids[k] == ev.answer[0])[0].tolist():
            if tuple(src.ids[k, begin : begin + n].tolist()) != ev.answer:
                continue
            origin = int(memory.chunk_tok_ep_idx[idx, j, begin])
            if batch.origins[origin][2] in ev.support and (
                src.valid[k, begin] if n == 1 else src.pairs[k, begin, n - 2]
            ):
                copy = True
                break
    prior = row.ids[: ev.start]
    collision = False
    if ev.kind in ("name", "owner"):
        name = normalize(tok.decode(list(ev.answer)))
        collision = any(prior[k : k + n] == ev.answer for k in range(len(prior))) or (" " + name + " ") in (
            " " + normalize(tok.decode(list(prior))) + " "
        )
    mtp = []
    for a in (1, 2, 3):
        k = p - a
        mtp.append(
            bool(
                k >= 0
                and b.mtp_labels[idx, a - 1, k] == ev.answer[0]
                and ev.support
                and set(ev.support) <= pool(k // 128)
            )
        )
    return dict(
        position=p,
        chunk=j,
        cutoff=cutoff,
        cue=ev.cue in query.lower(),
        scored=valid,
        attempted=attempted,
        nonempty=bool(visible),
        sufficient=ok,
        partial=bool(set(ev.support) & visible) and not ok,
        copy=copy,
        prior=collision,
        mtp=mtp,
        length=n,
        start=ev.start,
        channel=ev.channel,
        kind=ev.kind,
    )


def verify(batch, rows, tok):
    stats = Counter()
    src = None
    logs = []
    for idx, row in enumerate(rows):
        log = []
        for ev in row.events:
            if ev.kind in ("name", "owner") and src is None:
                src = masks(batch.memory)
            result = inspect_event(batch, row, tok, ev, idx, src)
            log.append(result)
            stats["events_" + ev.channel] += 1
            stats["repeats"] += int(ev.kind == "repeat")
            stats["name_actions"] += int(ev.kind == "name" and result["copy"])
            if not result["scored"]:
                raise ValueError(f"Invalid label {ev.kind}")
            if ev.channel in ("mixed", "book"):
                stats["dependent"] += 1
                if not result["sufficient"]:
                    raise ValueError(f"Incomplete support {row.book.scope.world} {result}")
                stats["supported"] += 1
                if ev.kind in ("name", "owner") and (result["prior"] or not result["copy"]):
                    raise ValueError(f"Copy gate {row.book.scope.world} {result}")
        logs.append(log)
    batch.stats.update(stats)
    return logs
