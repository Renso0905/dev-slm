"""Exact reductions for frozen, greedy development evaluation only."""

from collections import defaultdict

import torch

from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases, variant
from dev_slm.eval.generalization import trial
from dev_slm_readout.reader import LibraryReader


def slice_keys(probe, domain, style, tokenizer):
    """Same seven partitions as development_review.measure, computed before inference."""
    records = probe.request.book.records
    extra = max(0, len(records) - min(map(len, probe.supports), default=0))
    frame = {"inverse_rank": 1, "inverse_time": 2, "inverse_space": 3}.get(probe.family, 0)
    depth = {"links_2": 2, "links_3": 3}.get(probe.family, 0)
    return (
        f"domain/{domain}",
        f"frame/{frame}",
        f"length/{len(tokenizer.encode(probe.expected))}",
        f"wording/{style}",
        f"channel/{int(bool(records))}",
        f"distractors/{extra}",
        f"depth/{depth}",
    )


def measure_exact(reader, address, i, d, n, paired=True):
    """Short-circuit only failed conjunctions. Never stop at a promotion threshold."""
    generator = WorldGenerator(address, "development")
    counts = [0, 0]
    bins = defaultdict(lambda: [0, 0])
    evaluated = skipped = 0
    for j in range(n):
        domain = (j + address) % 4
        group = list(cases(generator, domain, j, i, d, reader.tokenizer))
        if not group:
            raise ValueError("Empty complete set")
        if i == 12 and (len(group) != 2 or len({p.family for p in group}) != 2):
            raise ValueError("Incomplete operator orders")
        for style in range(1 + int(paired)):
            # Keys are scoped to ONE family and wording. A failed domain alone
            # does not settle a different length, channel or diagnostic slice.
            seen = {}
            failed = set()
            for probe in group:
                question = variant(probe, style, d)
                keys = slice_keys(question, domain, style, reader.tokenizer)
                if failed.issuperset(keys):
                    skipped += 1
                    continue
                seen.update(dict.fromkeys(keys))
                result, _ = trial(reader, question, calls=4, rank=False)
                evaluated += 1
                if not result["correct"]:
                    failed.update(keys)
            counts[style] += int(not failed)
            for key in seen:
                bins[key][0] += int(key not in failed)
                bins[key][1] += 1
    print(reader.skill, evaluated, "responses evaluated,", skipped, "redundant responses skipped", flush=True)
    return dict(
        families=n,
        difficulty=d,
        names=[counts[0], n],
        wording=[counts[1], n] if paired else None,
        slices=dict(bins),
    )


class RankedReader(LibraryReader):
    """Share only the frozen prompt computation within a single diagnostic trial."""

    _prefix = None
    _in_trial = False

    def ranked_trial(self, probe):
        self._in_trial = True
        try:
            return trial(self, probe, calls=4, rank=True)
        finally:
            self._prefix = None
            self._in_trial = False

    def _pointer_prefill(self, ids, mask, memory):
        # The original rank path still revalidates the read and packs its
        # evidence. It never passes choices to free generation or reuses the
        # decoded answer. The KV cache is functional (decode returns a new one).
        if not self._in_trial:
            return super()._pointer_prefill(ids, mask, memory)
        manager, read = self._selection
        if self._prefix is None:
            result = super()._pointer_prefill(ids, mask, memory)
            self._prefix = manager, read, ids, mask, result
            return result
        owner, snapshot, tokens, allow, result = self._prefix
        same_mask = mask is allow or (mask is not None and allow is not None and torch.equal(mask, allow))
        if manager is not owner or read is not snapshot or not same_mask or not torch.equal(ids, tokens):
            raise ValueError("Diagnostic prefix changed within one trial")
        return result
