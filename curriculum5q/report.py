"""Reconcile generated schedules, source identities, real labels and restart samples. Review only."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dev_slm.data.corpus import lines, verify_files
from dev_slm.data.development_sources import sha
from dev_slm.train.development import digest
from dev_slm.train.scenarios import BREAKS, CASES

from .allocation import PIN, ROOT, Allocation, check
from .build import BASELINE, reconcile

REPORT = ROOT / "reports/unified_2m_phase5q.json"


def read(path):
    return json.loads(path.read_bytes())


def inventory(root):
    manifest = read(root / "manifest.json")
    files = ("schedule.jsonl", "accounting.json", "scenarios.json")
    check({k: sha(root / k) for k in files} == manifest["files"], "Damaged delivery ledger")
    check(
        manifest["plan_pin"] == PIN
        and manifest["training_authorized"] is False
        and manifest["phase6"] == "hold"
        and manifest["review_only"]
        and manifest["optimizer_steps"] == 0,
        "Wrong scope",
    )
    return manifest


def audit_schedule(a, root):
    worlds = {v["world"]: k for k, v in a.catalog.items()}
    used = set()
    counts = Counter()
    by_phase = Counter()
    bookings = {}
    from dev_slm.train.development import phase

    for n, r in enumerate(lines(root / "schedule.jsonl"), 1):
        w = a.slots[n]
        check(
            n == r["parent_slot"] == r["id"] and w["layout"] == r["layout"] and w["memory"] == r["memory"], "Moved slot"
        )
        expected = w["source"]
        if expected == "replay" and n not in a.retained:
            expected = "workshop"
            picks = []
            for i, ref in enumerate(r["lessons"]):
                anchor = ref["anchor"]
                key = worlds[ref["world"]]
                row = a.catalog[key]
                check(key not in used and row["split"] == "train" and digest(row) == ref["lineage"], "Family drift")
                check(
                    (n - 1) // 32 == (anchor - 1) // 32
                    and a.slots[anchor]["skill"] == row["skill"] == ref["skill"]
                    and a.slots[anchor]["difficulty"] == row["level"] == ref["level"]
                    and ref["layout"] == ("causal_ntp" if i else w["layout"])
                    and bool(row["book_ids"]) == (i == 0 and w["memory"]),
                    "Wrong lesson",
                )
                used.add(key)
                picks.append((key, anchor))
            bookings[n] = picks
        elif expected == "replay":
            check(all(r[k] == v for k, v in a.retained[n].items()), "Replay remap")
        check(r["source"] == expected, "Misclassified source")
        counts[expected] += 1
        by_phase[f"{phase((n - 1) // 32 + 1) + 1}/{expected}"] += 1
    check(counts == a.cfg["delivered_windows"], "Window allocation")
    return digest(bookings), by_phase


def reconcile_loader(ledger, counts, baseline, sources):
    total = ledger["total"]
    for key in ("padding", "head1", "head2", "head3", "head4", "prefix"):
        check(total[key] == counts[key], f"Loader mismatch {key}")
    check(
        counts["enabled"] == total["memory"] == 52251
        and counts["physical"] == 100007936
        and counts["dependent"] == counts["supported"] == baseline["dependent"] + 510,
        "Incomplete retrieval",
    )
    for width in (4, 8):
        check(counts[f"batches{width}"] * width == 97664, "Missing batches")
        for name in sources:
            key = f"targets_{width}_{name}"
            expected = ledger[name]["head1"] if name in ("workshop", "replay") else baseline[key]
            check(counts[key] == expected, f"Source targets changed {key}")


def report(index, workshop, tokenizer, checkpoint, folder):
    a = Allocation(index, workshop)
    cfg = a.cfg
    parent = read(index / "manifest.json")
    verify_files(index.resolve(), parent)
    check(
        sha(checkpoint) == cfg["initial_sha256"] and sha(tokenizer) == parent["monitor"]["tokenizer"], "Frozen assets"
    )
    root = folder / "candidate"
    manifest = inventory(root)
    check(
        inventory(folder / "replica") == manifest
        and sha(root / "manifest.json") == sha(folder / "replica/manifest.json"),
        "Build not reproducible",
    )
    check(
        manifest["allocation"] == a.fingerprint
        and manifest["corpus"] == cfg["corpus_sha256"]
        and manifest["workshop"] == cfg["workshop_sha256"]
        and manifest["pilot"] == cfg["pilot"],
        "Wrong parents",
    )
    scenarios = read(root / "scenarios.json")
    live = read(folder / "live.json")
    resumed = read(folder / "rehearsal.json")
    plans = read(root / "accounting.json")
    check(plans == reconcile(a, scenarios["none"]), "Budget drift")
    chosen, phase_sources = audit_schedule(a, root)
    check(
        chosen == live["selection"] == scenarios["none"]["selection"] and live["sources"] == cfg["delivered_windows"],
        "Selection mismatch",
    )
    check(
        set(scenarios) == set(CASES)
        and all(
            r["sources"] == live["sources"]
            and r["groups"] == 234
            and r["group_uses"] == [67, 68]
            and sum(r["delivered"].values()) == 61528
            for r in scenarios.values()
        ),
        "Scenario drift",
    )
    for result in (live, resumed):
        b = result["books"]
        check(
            result["optimizer_steps"] == 0
            and result["allocation"] == a.fingerprint
            and b["rows"] == 976
            and b["locations"] == b["visible_decoys"] == 510,
            "Book support or scope",
        )
    promoted = scenarios["pass"]
    check(
        resumed["controller"] == promoted["controller"]
        and resumed["selection"] == promoted["selection"]
        and resumed["monitor"] == parent["monitor"]
        and set(BREAKS) <= set(resumed["sampled_updates"])
        and len(resumed["sampled_updates"]) >= 15
        and resumed["widths"] == [4, 8]
        and all(resumed["workshop"][f"head{i}"] == promoted["workshop"][f"head{i}"] for i in range(1, 5)),
        "Bad continuation",
    )
    old = read(ROOT / "reports/unified_2m_phase5j.json")["loader"]
    reconcile_loader(plans, live["counts"], old, live["sources"])
    return dict(
        manifest=manifest,
        manifest_sha256=sha(root / "manifest.json"),
        phase6="hold",
        optimizer_steps=0,
        parent=cfg["parent"],
        initial=sha(checkpoint),
        model=cfg["model"],
        package_files=len(parent["implementation"]),
        package=digest(parent["implementation"]),
        verified_inputs=len(parent["files"]),
        baseline=BASELINE,
        implementation={p.name: sha(p) for p in sorted((ROOT / "curriculum5q").glob("*.py"))},
        evidence={name: sha(folder / name) for name in ("live.json", "rehearsal.json")},
        accounting=plans,
        windows_by_phase=phase_sources,
        loader=live,
        rehearsal=resumed,
        paths={
            case: dict(
                skills_and_levels=len(r["cells"]),
                selection=r["selection"],
                observations=r["workshop"]["segments"],
                head1=r["workshop"]["head1"],
                modes=r["modes"],
                delivered=r["delivered"],
            )
            for case, r in scenarios.items()
        },
        replay_suites=promoted["replay_suites"],
        replay_groups=promoted["groups"],
        uses=promoted["group_uses"],
        readiness=dict(
            allocation="review_only",
            training="blocked",
            independent_review="pending",
            capacity="unverified",
            training_authorized=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("index", "workshop", "tokenizer", "checkpoint", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = report(args.index, args.workshop, args.tokenizer, args.checkpoint, args.folder)
    if args.write:
        REPORT.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
    check(read(REPORT) == result, "Scorecard mismatch")
    print("Verified", sha(REPORT))
