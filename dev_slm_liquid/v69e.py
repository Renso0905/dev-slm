"""v6.9E frozen factorial evaluation and archive reconstruction."""

import argparse
from pathlib import Path

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v64_eval import DEPTH
from .v68k_train import locked
from .v69d_eval import score, snapshots
from .v69d_rules import LOCK as PRIOR
from .v69d_rules import bits, recovery
from .v69d_rules import design as previous
from .v69e_panels import panels

LOCK = "8ac15c866c87dff765d3d675eb8e5c2f56a79092686ec32aa813bbf7da62fb80"
PLAN = Path("reports/bi_liquid_v69e_plan.json")


def design():
    spec = locked(PLAN, LOCK)
    old = previous()
    require(spec["v69d_plan"] == PRIOR and spec["depth"] == DEPTH, "Previous plan drift")
    require(
        all(spec[k] == old[k] for k in ("models", "reader", "schedule", "ages", "gain", "thresholds")), "Cohort drift"
    )
    return spec


def contrast(trace, method, axis):
    """Sum of three paired differences, preserving exact integer thresholds."""

    def groups(e, c):
        return trace[f"e{e}c{c}"][method]["groups"]

    if axis == "evidence":
        return sum(groups(5, c) - groups(1, c) for c in (0, 3, 6))
    return sum(groups(e, 6) - groups(e, 0) for e in (1, 3, 5))


def compare(row, reference, spec):
    masks = {k: bits(v) for k, v in row.items()}
    rule = spec["thresholds"]
    comp = recovery(masks["native"], masks[spec["primary"]], masks["corrected"], rule)
    current = row["corrected"]["groups"]
    use = min(current, reference) >= rule["groups_min"] and 100 * current >= spec["retention_pct"] * reference
    return dict(
        recovery=comp["passed"],
        use=use,
        both=use and comp["passed"],
        recovered=comp["recovered"],
        missed=comp["missed"],
    )


def decisions(records, spec):
    ages = list(map(str, spec["ages"]))
    cells = list(spec["panel"]["prompts"])
    require(set(records) == set(spec["models"]), "Incomplete cohort")
    checks = {}
    for key, trace in records.items():
        require(set(trace) == set(ages), "Missing age")
        checks[key] = {}
        for age, rows in trace.items():
            require(
                set(rows) == set(cells) and all(set(r) == set(spec["methods"]) for r in rows.values()),
                "Incomplete cell",
            )
            ref = rows[spec["reference"]]["corrected"]["groups"]
            checks[key][age] = {name: compare(row, ref, spec) for name, row in rows.items()}
    gates = {}
    threshold = spec["thresholds"]["models_min"]
    for gate in ("recovery", "use", "both"):
        passed = {name: sorted(k for k, v in checks.items() if all(v[a][name][gate] for a in ages)) for name in cells}
        joint = sorted(set.intersection(*(set(v) for v in passed.values())))
        gates[gate] = dict(cells=passed, joint=joint, passed=len(joint) >= threshold)
    effects = {}
    for axis in ("evidence", "competition"):
        effects[axis] = {}
        for method in spec["methods"]:
            diffs = {k: [contrast(t[a], method, axis) for a in ages] for k, t in records.items()}
            cutoff = 3 * spec["contrast_groups"]
            up = sum(min(v) >= cutoff for v in diffs.values())
            down = sum(max(v) <= -cutoff for v in diffs.values())
            result = "increase" if up >= threshold else "decrease" if down >= threshold else "unresolved"
            effects[axis][method] = dict(up=up, down=down, result=result, sums=diffs)
    return dict(checks=checks, gates=gates, effects=effects, robust=gates["both"]["passed"])


def run(a):
    require(not a.report.exists(), "Use a new report path")
    spec = design()
    inputs, y, hashes = panels(a, spec["seed"])
    require(hashes == spec["panel"], "Input drift")
    models = snapshots(a, previous())
    print("Verified", len(models), "snapshots and", len(inputs), "panels", flush=True)
    records = {k: {str(t): {} for t in spec["ages"]} for k in spec["models"]}
    y = y.cuda()
    for name, ids in inputs.items():
        ids = ids.cuda()
        for (key, age), (model, fp) in models.items():
            row = score(model, ids, y, matches=int(name[1]))
            require(_fingerprint(model) == fp, "Model changed")
            records[key][age][name] = {m: row[m] for m in spec["methods"]}
            print(name, key, age, "verified", flush=True)
    result = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, records=records, decisions=result))
    print("Robust transfer", result["robust"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "origin", "report"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
