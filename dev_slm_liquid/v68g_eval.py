"""Frozen v6.8G scoring and prospective stream-level decisions."""

import argparse
from pathlib import Path

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_panel import panel
from .v68b_train import LAST
from .v68e_eval import AGES, evaluate
from .v68e_train import LATE, SEED
from .v68f_eval import summary
from .v68f_train import HISTORIES
from .v68g_train import LOCK, TAILS, frozen, validate

CONTROLS = ("1152", "960")


def outcome(trace):
    require(set(trace) == set(map(str, AGES)), "Incomplete checkpoint grid")
    first = next((i for i in AGES if trace[str(i)]["corrected"]["groups"] >= 35), None)
    late = all(
        row["corrected"]["groups"] >= 35 and row["aligned"] >= 0.8 and row["D"] > 0
        for row in (trace["2208"], trace["2304"])
    )
    return dict(**summary(trace), first_ge35=first, presence=late, delayed=late and first in (2112, 2208))


def compare(matrix):
    require(
        set(matrix) == set(HISTORIES) and all(set(row) == set(TAILS) for row in matrix.values()), "Incomplete matrix"
    )
    counts = {}
    for h, row in matrix.items():
        totals = {k: sum(r[k] for r in row.values()) for k in ("presence", "delayed", "strong")}
        counts[h] = dict(**totals, mean=round(sum(sum(r["late"]) for r in row.values()) / (len(TAILS) * len(LATE)), 7))
    paired = {}
    for h in CONTROLS:
        contrasts = {}
        for s in TAILS:
            a, b = matrix["672"][s], matrix[h][s]
            delta = sum(a["late"]) - sum(b["late"])
            contrasts[s] = dict(presence=a["presence"] - b["presence"], mean=round(delta / len(LATE), 7))
        results = [v["presence"] for v in contrasts.values()]
        paired[h] = dict(
            streams=contrasts,
            wins=results.count(1),
            ties=results.count(0),
            losses=results.count(-1),
            rate_difference=sum(results) / len(results),
        )
    unique = [s for s in TAILS if matrix["672"][s]["delayed"] and not any(matrix[h][s]["presence"] for h in CONTROLS)]
    return dict(
        counts=counts,
        paired=paired,
        distinctive_streams=unique,
        late_repeat=counts["672"]["presence"] >= 3,
        delayed_advantage=len(unique) >= 3,
    )


def run(a):
    plan = frozen()
    require(not a.report.exists() and read(a.out / "plan.json") == plan, "Existing output or wrong plan")
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    other, labels, _, _ = panel(a)
    hashes = dict(prompts=digest(x.cpu()), labels=digest(y.cpu()), reassigned=digest(other))
    require(
        len(y) == 2400 and hashes == plan["frozen_panel_reference"] and digest(labels.cpu()) == hashes["labels"],
        "Panel drift",
    )
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records, matrix, forks = {}, {}, {}
    for h in HISTORIES:
        row = a.out / h
        forks[h] = read(row / "fork.json")
        matrix[h], records[h] = {}, {}
        for s in TAILS:
            folder = row / str(s)
            info = read(folder / "verified.json")
            validate(info, plan, h, s, forks[h]["moments"])
            trace = evaluate(small, folder, x, y, direction, other.cuda(), h, None)
            result = outcome(trace)
            matrix[h][s] = result
            records[h][s] = dict(**info, trace=trace)
            print(h, s, result["late"], trace[str(LAST)]["aligned"], result["presence"], flush=True)
    stats = compare(matrix)
    save(a.report, dict(plan_sha256=LOCK, **hashes, forks=forks, records=records, matrix=matrix, stats=stats))
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "out", "report"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
