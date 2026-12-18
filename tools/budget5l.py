"""Counterfactual length accounting only. Never emits a training schedule."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from dev_slm.train.development import SKILLS, Pilot
from tools.check5l import verify_files
from tools.experience5l.catalog import line, targets
from tools.experience5l.generator import seed_for


def fit(rows, n):
    """One observation per family. Plan independent segments for local stories only."""
    pool = []
    seen = set()
    for j, v in enumerate(rows):
        if v["split"] != "train" or v["book_ids"] or v["variant"] != seed_for("packing", v["family"]) % 2:
            continue
        if v["family"] in seen:
            raise ValueError("Repeated family")
        seen.add(v["family"])
        pool.append((v["token_count"], j))
    pool.sort()
    # One third long triples. Reserve the space needed by each remaining segment.
    triples = n // 3
    quads = n - triples
    if len(pool) < 3 * triples + 4 * quads:
        raise ValueError("Insufficient local families")
    for _ in range(triples):
        group = []
        free = 1020
        for later in (2, 1, 0):
            limit = free - sum(sz for sz, _ in pool[:later])
            take = bisect_right(pool, (limit, len(rows))) - 1
            if take < 0:
                raise ValueError("No feasible triple")
            size, j = pool.pop(take)
            group.append(rows[j])
            free -= size
        yield group
    # Pair opposite ends twice to balance the lengths of the shorter lessons.
    chunk = pool[: 4 * quads]
    pairs = sorted((a + b, j, k) for (a, j), (b, k) in zip(chunk[: 2 * quads], reversed(chunk)))
    for (_, a, b), (_, c, d) in zip(pairs[:quads], reversed(pairs)):
        group = [rows[i] for i in (a, b, c, d)]
        if sum(v["token_count"] for v in group) > 1020:
            raise ValueError("No feasible quartet")
        yield group


def budget(root, pin):
    manifest = verify_files(root, pin)
    train = manifest["summary"]["splits"]["train"]
    rows = [json.loads(s) for s in (root / "lineage.jsonl").read_bytes().splitlines()]
    eligible = sum(v["split"] == "train" and not v["book_ids"] and v["variant"] == 0 for v in rows)
    cap = Pilot().sources["replay"]
    # Use only the observed aggregate number of prefix windows as a cost comparator.
    baseline = json.loads((Path(__file__).resolve().parents[1] / "reports/unified_2m_phase5j.json").read_bytes())
    old = baseline["replay"]["windows"]
    total = baseline["loader"]["targets_8_replay"]
    prefixes, remainder = divmod(sum(baseline["replay"]["tokens"].values()) - total, 95)
    if remainder or old != cap or prefixes != 525:
        raise ValueError("Historical comparator changed")
    used = []
    slots = Counter()
    heads = Counter()
    sizes = Counter()
    for j, group in enumerate(fit(rows, cap)):
        sizes[str(len(group))] += 1
        ns = [r["token_count"] for r in group]
        if not (129 <= ns[0] and sum(ns) <= 1020):
            raise ValueError("Over budget")
        used.append(sum(ns))
        for r in group:
            slots[f"{SKILLS[r['skill']]}/{r['level']}"] += 1
        for h, t in enumerate(targets(ns[0], "prefix_lm" if j < prefixes else "causal_ntp"), 1):
            heads[str(h)] += t + sum(max(0, v - h + 1) for v in ns[1:])
    return dict(
        manifest=pin,
        scenario="hypothetical independent local segments",
        schedule_emitted=False,
        standalone_padding_fraction=train["padding"] / (1024 * train["rows"]),
        local_families_available=eligible,
        windows=cap,
        prefixes=prefixes,
        families=sum(slots.values()),
        cells=slots,
        segments_per_window=sizes,
        length_range=[min(used), max(used)],
        over_15pct_padding=sum(1020 - u > 153.6 for u in used),
        padding_fraction=(cap * 1020 - sum(used)) / (1024 * cap),
        content=sum(used),
        estimated_heads=heads,
        prior_replay_head1=total,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    result = budget(args.root, args.manifest)
    with args.out.open("xb") as out:
        out.write(line(result))
    print(result)
