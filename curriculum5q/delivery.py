"""Feed the existing tentative-update loader. No authorization, optimizer or model changes."""

from collections import Counter
from dataclasses import replace
from time import perf_counter

import numpy as np

from dev_slm.data.collator import CollatedBatch
from dev_slm.data.corpus import PackedCorpus
from dev_slm.data.development_stream import Observation
from dev_slm.data.events import Event
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest, plan_update, restore
from dev_slm.train.development_runtime import prepared_update
from tools.experience5l.catalog import describe, inputs
from tools.experience5l.generator import generate

from .allocation import Allocation, address, check


def lesson(row, tok, layout, enabled):
    """Regenerate only the selected training family. Verify lineage before creating its observation."""
    a = address(row)
    check(a.family == row["family"] and a.world == row["world"] and row["split"] == "train", "Reserved observation")
    e = generate(a)
    obs = e.observation(tok, row["source"], layout, enabled)
    check(describe(e, tok, obs.ids) == row, "Catalog regeneration mismatch")
    events = ()
    if e.records:
        # Metadata used only by the collator's post-pack audit. The target is part of the observed activity.
        active = next(r for r in e.records if r.key == "place" and r.uid in e.support)
        name = active.text.split()[-1].rstrip(".")
        pos = e.text.index(name, e.evidence_start)
        start = len(tok.encode(e.text[:pos].rstrip()))
        end = len(tok.encode(e.text[: pos + len(name)]))
        check(name not in e.text[:pos] and 128 <= start + 3 < end + 3 <= 256, "Unsafe location target")
        events = (Event("collection", start, obs.ids[start:end], e.support, "book", ""),)
    return replace(obs, source="workshop", events=events), e


def replacement(allocation, w, extra, tok):
    n = w["id"]
    check(w["source"] == "replay" and w["skill"] is None and w["delivered"] == "fixed", "Adaptive slot override")
    if n in allocation.retained:
        groups = allocation.retained[n]["records"]
        parts = [tuple(allocation.groups[i]["ids"]) for i in groups]
        return (
            Observation(
                Book(Scope(f"local-{n}", "train"), ()),
                parts[0],
                "replay",
                w["layout"],
                w["memory"],
                segments=tuple(parts[1:]),
            ),
            (),
            None,
        )
    picks = extra[n]
    observations = []
    for i, (k, _) in enumerate(picks):
        row = allocation.catalog[k]
        obs, e = lesson(row, tok, w["layout"] if not i else "causal_ntp", w["memory"] if not i else False)
        if not i:
            primary = e
        observations.append(obs)
    check(1 <= len(observations) <= 4 and sum(len(r.ids) for r in observations) <= 1020, "Workshop overflow")
    check(not any(r.book.records or r.allowed or r.events for r in observations[1:]), "Book in local tail")
    return observations[0], tuple(r.ids for r in observations[1:]), primary


def local_segments(parts, tok):
    """One independent causal sequence per observation. No context, memory or target spans a boundary."""
    for ids in parts:
        n = len(ids)
        check(129 <= n <= 1020 and all(16 <= v < 8192 or v == 11 for v in ids), "Unsafe workshop segment")
        labels = np.full((1, 4, n), -100, dtype=np.int64)
        sequence = (*ids, tok.eos_id)
        for h in range(1, 5):
            labels[0, h - 1, : n + 1 - h] = sequence[h:]
        yield CollatedBatch("causal_ntp", np.asarray([ids], dtype=np.int64), labels[:, 0], labels[:, 1:], None, None)


def attach(batch, idx, row, tails, tok):
    """Use the trainer's existing independent segment interface, with separate workshop accounting."""
    start = perf_counter()
    s = dict(batch.stats, scored=list(batch.stats["scored"]), by_source=dict(batch.stats["by_source"]))
    check(row.source == "workshop" and not row.segments and s["sources"]["workshop"] == 1, "Incorrect workshop batch")
    check(
        np.array_equal(batch.batch.input_ids[idx, :96], row.ids[:96])
        and np.array_equal(batch.batch.input_ids[idx, 100 : len(row.ids) + 4], row.ids[96:]),
        "Mismatched packed row",
    )
    n = sum(map(len, tails))
    check(len(row.ids) + n <= 1020 and n <= s["padding"] and "workshop_segments" not in s, "Invalid workshop charge")
    segments = tuple(local_segments(tails, tok))
    for h in range(4):
        s["scored"][h] += sum(len(ids) - h for ids in tails)
    s["padding"] -= n
    s["valid"] += n
    s["padding_warning"] = s["padding"] > s["physical"] * 0.15
    s["compute_positions"] += n
    s["by_source"]["workshop"] += n
    s["workshop_segments"] = len(segments) + 1
    s["cpu_seconds"] += perf_counter() - start
    return replace(batch, stats=s, segments=(*batch.segments, *segments))


class _Update:
    def __init__(self, corpus, plan, extra):
        self.corpus = corpus
        self.ordered = iter(plan["windows"])
        self.extra = extra
        self.rows = {}

    def observe(self, w, tok):
        check(w == next(self.ordered) and tok is self.corpus.tok, "Changed delivery order")
        if w["source"] != "replay":
            return self.corpus.base.observe(w, tok)
        row, tails, _ = replacement(self.corpus.allocation, w, self.extra, tok)
        if row.source == "workshop":
            self.rows[w["id"]] = (row, tails)
        return row


class Curriculum:
    def __init__(self, index, folder, tokenizer):
        self.allocation = Allocation(index, folder)
        self.tok = inputs(tokenizer)
        self.base = PackedCorpus(index, self.tok)
        check(self.base.review_only and self.base.slots == self.allocation.slots, "Expected pinned 5J")
        self.monitor = self.base.monitor
        self.validation = self.base.validation

    def identity(self):
        raise PermissionError("Phase 5Q candidate only. Phase 6 on hold.")

    def snapshot(self, state, cursor):
        check(cursor.update == state["update"], "Unpaired state")
        data = dict(controller=digest(state), cursor=cursor.record())
        return data, digest([self.allocation.fingerprint, data])

    def resume(self, state, data, pin):
        check(
            data["controller"] == digest(restore(state)) and digest([self.allocation.fingerprint, data]) == pin,
            "Mismatched checkpoint or allocator",
        )
        c = self.allocation.restore(data["cursor"], digest([self.allocation.fingerprint, data["cursor"]]))
        check(c.update == state["update"], "Wrong allocation boundary")
        return c

    def prepare(self, state, cursor, size=8):
        """Return tentative state, tentative family cursor, plan, real batches and the delivery ledger."""
        plan = plan_update(restore(state))
        after, extra = self.allocation.route(plan, cursor)
        source = _Update(self, plan, extra)
        new, actual, batches = prepared_update(state, self.tok, source, size)
        check(plan == actual and next(source.ordered, None) is None, "Sampler drift")
        for n, (row, tails) in source.rows.items():
            j, i = divmod((n - 1) % 32, size)
            batches[j] = attach(batches[j], i, row, tails, self.tok)
        delivered = Counter()
        for batch in batches:
            s = dict(batch.stats, scored=list(batch.stats["scored"]), by_source=dict(batch.stats["by_source"]))
            check(
                sum(s["by_source"].values()) == s["scored"][0]
                and not s["duplicates"]
                and not s["fixture"]
                and s.get("dependent", 0) == s.get("supported", 0),
                "Bad integrated batch",
            )
            delivered.update(s["sources"])
        ledger = dict(
            update=plan["update"],
            delivered=dict(delivered),
            workshop=extra,
            replay=[w["id"] for w in plan["windows"] if w["id"] in self.allocation.retained],
        )
        return new, after, plan, batches, ledger
