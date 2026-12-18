"""Emit a delivery ledger, retaining exact 5J addresses and explicit workshop lineage."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dev_slm.data.development_sources import sha
from dev_slm.train.development import SKILLS, digest, initial, restore
from dev_slm.train.scenarios import CASES, advance_plan
from tools.experience5l.catalog import targets

from .allocation import PIN, ROOT, Allocation, Cursor, check

BASELINE = "3646bb9a317ba8caf598a8408bb293745bb5005550e0f387f52af190d0cae741"


def account(lengths, w):
    n = sum(lengths)
    check(129 <= lengths[0] and min(lengths) > 0 and n <= 1020, "Bad independent pack")
    stats = Counter(
        windows=1,
        content=n,
        padding=1020 - n,
        registers=4,
        segments=len(lengths),
        prefix=int(w["layout"] == "prefix_lm"),
        memory=int(w["memory"]),
        over_15pct_padding=int(1020 - n > 153.6),
    )
    for h, v in enumerate(targets(lengths[0], w["layout"]), 1):
        stats[f"head{h}"] = v + sum(max(0, k + 1 - h) for k in lengths[1:])
    return stats


def trajectory(a, case, ledger=None):
    check(case in CASES, "Unknown rehearsal")
    cursor = Cursor()
    s = initial()
    totals = Counter()
    sources = Counter()
    layout = Counter()
    cells = Counter()
    assignments = {}
    modes = Counter()
    suites = defaultdict(Counter)
    usage = Counter()
    for _ in range(3052):
        plan = advance_plan(s, case)
        cursor, extra = a.route(plan, cursor)
        assignments.update(extra)
        anchors = {w["id"]: w for w in plan["windows"]}
        for w in plan["windows"]:
            n = w["id"]
            key = w["source"]
            if case == "none":
                check(all(a.slots[n][k] == v for k, v in w.items()), "Changed no-feedback plan")
            delivered = {"id": n, "parent_slot": n, "layout": w["layout"], "memory": w["memory"]}
            if n in extra:
                key = "workshop"
                lengths = []
                records = []
                for i, (family, anchor) in enumerate(extra[n]):
                    row = a.catalog[family]
                    ref = anchors[anchor]
                    check(
                        (row["skill"], row["level"]) == (ref["skill"], ref["difficulty"])
                        and bool(row["book_ids"]) == (w["memory"] and i == 0),
                        "Unmatched delivery",
                    )
                    cells[f"{SKILLS[row['skill']]}/{row['level']}"] += 1
                    modes[row["mode"]] += 1
                    lengths.append(row["token_count"])
                    records.append(
                        dict(
                            world=row["world"],
                            anchor=anchor,
                            skill=row["skill"],
                            level=row["level"],
                            layout=w["layout"] if not i else "causal_ntp",
                            lineage=digest(row),
                        )
                    )
                delivered["lessons"] = records
                totals.update(account(lengths, w))
                layout[len(lengths)] += 1
            elif key == "replay":
                replay = a.retained[n]
                delivered.update(replay)
                lengths = []
                for i, g in enumerate(replay["records"]):
                    usage[g] += 1
                    r = a.groups[g]
                    counts = suites[r["suite"]]
                    lengths.append(r["n"])
                    counts.update(appearances=1, content=r["n"], lead=int(i == 0))
                    counts["head1"] += r["n"] - (95 if i == 0 and w["layout"] == "prefix_lm" else 0)
            delivered["source"] = key
            sources[key] += 1
            if ledger is not None:
                ledger.write((json.dumps(delivered, sort_keys=True, separators=(",", ":")) + "\n").encode())
    restore(s)
    check(len(cursor.used) == len(set(cursor.used)) == sum(cells.values()) and len(assignments) == 976, "Reuse")
    check(sources == a.cfg["delivered_windows"] and sum(s["delivered"].values()) == 61528, "Wrong allocation")
    check(case != "pass" or len(cells) == 39, "Incomplete synthetic skill path")
    check(case != "none" or all(not k.endswith("/2") for k in cells), "Unearned difficulty")
    return dict(
        selection=digest(assignments),
        sources=sources,
        cells=cells,
        delivered=s["delivered"],
        controller=digest(s),
        workshop=totals,
        segments=layout,
        modes=modes,
        replay_suites=suites,
        group_uses=[min(usage.values()), max(usage.values())],
        groups=len(usage),
    )


def reconcile(a, plan):
    path = ROOT / "reports/unified_2m_phase5j.json"
    check(sha(path) == BASELINE, "Changed baseline")
    report = json.loads(path.read_bytes())
    prior = report["accounting"]
    before = Counter()
    after = Counter()
    import_data = report["replay"]
    for n, row in a.retained.items():
        lengths = [a.groups[i]["n"] for i in row["records"]]
        after.update(account(lengths, a.slots[n]))
    check(after["head1"] == sum(v["head1"] for v in plan["replay_suites"].values()), "Replay target drift")
    # The pinned baseline has exactly one primary prefix discount, all other documents reset.
    before.update(
        windows=import_data["windows"],
        segments=sum(v["occurrences"] for v in import_data["suites"].values()),
        registers=4 * import_data["windows"],
        memory=1022,
        prefix=525,
        over_15pct_padding=0,
        content=sum(import_data["tokens"].values()),
    )
    before["padding"] = 1020 * before["windows"] - before["content"]
    for i in range(1, 5):
        h = f"head{i}"
        before[h] = sum(v[h] for v in import_data["suites"].values())
    total = Counter(prior)
    total.subtract(before)
    total.update(after)
    total.update(plan["workshop"])
    check(
        total["content"] + total["padding"] + total["registers"] == 100007936
        and total["prefix"] == 24416
        and total["memory"] == 52251,
        "Wrong physical budget",
    )
    return dict(
        prior=prior,
        prior_replay=before,
        replay=after,
        workshop=plan["workshop"],
        total=total,
        replay_content_fraction=after["content"] / total["content"],
        replay_head1_fraction=after["head1"] / total["head1"],
    )


def build(a, out):
    out.mkdir(parents=True)
    with (out / "schedule.jsonl").open("xb") as stream:
        base = trajectory(a, "none", stream)
    result = dict(none=base)
    for case in CASES:
        if case != "none":
            result[case] = trajectory(a, case)
        run = result[case]
        print(case, len(run["cells"]), run["workshop"]["segments"], run["workshop"]["padding"], flush=True)
    check(
        all((r["replay_suites"], r["sources"]) == (base["replay_suites"], base["sources"]) for r in result.values()),
        "Adaptive decisions changed replay",
    )
    for name, obj in (("scenarios", result), ("accounting", reconcile(a, base))):
        (out / (name + ".json")).write_text(json.dumps(obj, sort_keys=True, indent=2), encoding="utf8")
    manifest = dict(
        schema=a.cfg["schema"],
        phase6="hold",
        review_only=True,
        training_authorized=False,
        optimizer_steps=0,
        plan_pin=PIN,
        corpus=a.cfg["corpus_sha256"],
        workshop=a.cfg["workshop_sha256"],
        allocation=a.fingerprint,
        schedule="synthetic_none",
        pilot=a.cfg["pilot"],
        files={k: sha(out / k) for k in ("schedule.jsonl", "scenarios.json", "accounting.json")},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf8")
    print(sha(out / "manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "workshop", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(Allocation(args.index, args.workshop), args.out)
