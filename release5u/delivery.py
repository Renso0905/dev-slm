"""Adaptive 10-source preparation with a second accounting path from the delivered observations."""

from collections import Counter

import numpy as np

from curriculum5q.allocation import check
from curriculum5q.delivery import attach, replacement
from dev_slm.train.development import digest, plan_update, restore
from dev_slm.train.development_runtime import prepared_update
from readiness5t.census import lengths
from training5r.ledger import bind, validate
from training5r.stream import NAMES, charges


def verify_counts(row, parts, plan, extra, allocation):
    """Recompute attribution from individual lengths, never from a no-feedback trajectory."""
    validate(row)
    totals = Counter(dict.fromkeys(NAMES, 0))
    windows = totals.copy()
    heads = [0] * 4
    for w, ns in zip(plan["windows"], parts, strict=True):
        n = w["id"]
        key = w["source"]
        if n in extra:
            key = "workshop"
            check(ns == [allocation.catalog[f]["token_count"] for f, _ in extra[n]], "Workshop length")
        elif key == "replay":
            check(ns == [allocation.groups[i]["n"] for i in allocation.retained[n]["records"]], "Replay length")
        h = lengths(ns, w["layout"] == "prefix_lm")
        totals[key] += h[0]
        windows[key] += 1
        heads = [a + b for a, b in zip(heads, h, strict=True)]
    check(
        len(parts) == 32
        and row["width"] == 8
        and totals == row["targets"]
        and windows == row["windows"]
        and heads == row["heads"],
        "Source target or head mismatch",
    )


def verify_batch(batch, observations, tok):
    """Verify main sequences and all independently packed tails including EOS, padding and register gaps."""
    groups = {}
    workshop = []
    for obs, tails in observations:
        for ids in obs.segments:
            groups.setdefault((len(ids) - 1) // 128, []).append(ids)
        workshop.extend([[ids] for ids in tails])
    expected = [*groups.values(), *workshop]
    for segment, seqs in zip(
        [batch.batch, *batch.segments], [[o.ids for o, _ in observations], *expected], strict=True
    ):
        main = segment is batch.batch
        mode = observations[0][0].layout if main else "causal_ntp"
        check(segment.mode == mode and segment.prefix_len == (96 if mode == "prefix_lm" else None), "Layout drift")
        width = 1024 if main else max(map(len, seqs))
        x = np.full((len(seqs), width), tok.pad_id, dtype=np.int64)
        y = np.full((len(seqs), 4, width), -100, dtype=np.int64)
        for i, ids in enumerate(seqs):
            a = (*ids[:96], *tok.reg_ids, *ids[96:]) if main else ids
            x[i, : len(a)] = a
            seq = (*a, tok.eos_id)
            for h in range(1, 5):
                if main and mode == "causal_ntp":
                    y[i, h - 1, : 96 - h] = seq[h:96]
                start = 99 if main else 0
                end = len(seq) - h
                if end > start:
                    y[i, h - 1, start:end] = seq[start + h :]
        check(
            np.array_equal(x, segment.input_ids)
            and np.array_equal(y[:, 0], segment.ntp_labels)
            and np.array_equal(y[:, 1:], segment.mtp_labels),
            "Delivered input or label drift",
        )


def prepare(corpus, state, cursor):
    before = digest(state)
    plan = plan_update(restore(state))
    allocator = corpus.allocation
    after, extra = allocator.route(plan, cursor)
    observed = []

    class Source:
        def observe(self, w, tok):
            check(w == plan["windows"][len(observed)] and tok is corpus.tok, "Delivery order")
            if w["source"] == "replay":
                obs, tails, _ = replacement(allocator, w, extra, tok)
            else:
                obs, tails = corpus.base.observe(w, tok), ()
            key = "workshop" if w["id"] in extra else w["source"]
            check(obs.source == key and obs.layout == w["layout"] and not obs.fixture, "Observation mismatch")
            observed.append((obs, tails))
            return obs

    new, actual, batches = prepared_update(state, corpus.tok, Source(), 8)
    check(plan == actual and len(observed) == 32 and digest(state) == before, "Nontransactional delivery")
    for i, b in enumerate(batches):
        group = observed[8 * i : 8 * i + 8]
        for j, (o, tails) in enumerate(group):
            if o.source == "workshop":
                b = attach(b, j, o, tails, corpus.tok)
                batches[i] = b
        verify_batch(b, group, corpus.tok)
    ledger = dict(
        update=new["update"],
        delivered=dict(Counter(o.source for o, _ in observed)),
        workshop=extra,
        replay=[w["id"] for w in plan["windows"] if w["id"] in allocator.retained],
    )
    row = dict(update=new["update"], plan=digest(plan), ledger=digest(ledger), width=8, **charges(batches, ledger))
    parts = [[len(o.ids), *map(len, o.segments), *map(len, tails)] for o, tails in observed]
    bind(plan, extra, allocator.retained, row, cursor, after)
    verify_counts(row, parts, plan, extra, allocator)
    return new, after, plan, batches, dict(row=row, parts=parts)
