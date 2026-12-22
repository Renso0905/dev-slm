"""Exact paired group recovery on all frozen panels and ages."""

from pathlib import Path

from .pass_report import require
from .v68k_train import locked

LOCK = "ededeb7b099302c955a448ec0fd8219b684d0065aa035b51925f3d9cff4fd6a1"
PLAN = Path("reports/bi_liquid_v69d_plan.json")


def design():
    return locked(PLAN, LOCK)


def archive(spec):
    return locked(Path("reports/bi_liquid_v69c.json"), spec["scores_sha256"])["records"][str(spec["reader"])]


def bits(row):
    value = int(row["mask"], 16)
    require(
        0 <= value < 1 << 300
        and value.bit_count() == row["groups"]
        and row["groups"] * 4 <= row["pairs"] <= 1200
        and row["pairs"] * 2 <= row["words"] <= 2400,
        "Invalid scores",
    )
    return value


def recovery(native, lookup, corrected, rule):
    gap = corrected.bit_count() - native.bit_count()
    gain = lookup.bit_count() - native.bit_count()
    missed = corrected & ~native
    recovered = (lookup & missed).bit_count()
    eligible = gap >= rule["gap_min"]
    passed = (
        eligible
        and lookup.bit_count() >= rule["groups_min"]
        and 100 * gain >= rule["net_pct"] * gap
        and 100 * recovered >= rule["exact_pct"] * missed.bit_count()
    )
    return dict(
        gap=gap,
        gain=gain,
        missed=missed.bit_count(),
        recovered=recovered,
        gained_native=(lookup & ~native).bit_count(),
        lost_native=(native & ~lookup).bit_count(),
        gained_corrected=(lookup & ~corrected).bit_count(),
        lost_corrected=(corrected & ~lookup).bit_count(),
        net=round(gain / gap, 7) if eligible else None,
        exact=round(recovered / missed.bit_count(), 7) if eligible else None,
        passed=passed,
    )


def check(row, ref):
    for k in ("native", "corrected", "reversed"):
        require({field: row[k][field] for field in ("words", "pairs", "groups")} == ref[k], "v6.9C control drift")


def decisions(records, spec, prior):
    names = tuple(spec["panel"]["prompts"])
    ages = tuple(map(str, spec["ages"]))
    require(set(records) == set(spec["models"]), "Incomplete trajectories")
    outcomes = {}
    for key, panels in records.items():
        require(set(panels) == set(names), "Panel drift")
        outcomes[key] = {}
        for name, trace in panels.items():
            require(set(trace) == set(ages), "Age drift")
            rows = {}
            for age, row in trace.items():
                require(set(row) == set(spec["methods"]), "Method drift")
                if name == "held":
                    check(row, prior[key][spec["schedule"]][age])
                masks = {k: bits(v) for k, v in row.items()}
                rows[age] = {
                    arm: recovery(masks["native"], masks[arm], masks["corrected"], spec["thresholds"])
                    for arm in (spec["primary"], "single", "blend")
                }
            outcomes[key][name] = rows
    counts = {}
    for method in (spec["primary"], "single", "blend"):
        passes = {
            name: [k for k, v in outcomes.items() if all(v[name][a][method]["passed"] for a in ages)] for name in names
        }
        joint = sorted(set.intersection(*(set(keys) for keys in passes.values())))
        counts[method] = dict(by_panel=passes, joint=joint)
    threshold = spec["thresholds"]["models_min"]
    test = counts[spec["primary"]]
    return dict(
        comparisons=outcomes,
        passes=counts,
        held=len(test["by_panel"]["held"]) >= threshold,
        transfer=len(test["joint"]) >= threshold,
    )
