"""Paired trajectory decisions with exact arithmetic across frequency permutations."""

from pathlib import Path

from .pass_report import require
from .v68k_train import locked
from .v69d_rules import bits
from .v69f_rules import LOCK as PRIOR
from .v69f_rules import design as previous
from .v69g_panels import CELLS, FAMILIES

PLAN = Path("reports/bi_liquid_v69g_plan.json")
LOCK = "ad99617032d6bd3964c80b03b3816bb69b22f3e9bfffc60060b3109c947b4365"
VIEWS = {"automatic": "", "final": "fixed_"}


def design():
    s = locked(PLAN, LOCK)
    f = previous()
    keys = ("reader", "models", "ages", "depth", "gain", "training_targets", "schedule")
    require(s["families"] == FAMILIES and s["v69f_plan"] == PRIOR and all(s[k] == f[k] for k in keys), "Design drift")
    return s


def differences(rows, prefix):
    def count(name, method):
        return rows[name][prefix + method]["groups"]

    result = {}
    for family, names in FAMILIES.items():
        result[family] = {m: sum(count(c, m) - count(c, "rows") for c in names) for m in ("starts", "sample")}
    return result


def votes(sums, g):
    needed = g["primary"]
    control = g["balanced"]
    out = {}
    for method in ("starts", "sample"):
        for name, v in sums.items():
            cutoff = -g["tolerance"] if name == control else g["gain"]
            out[f"{method}_{name}"] = v[method] >= len(FAMILIES[name]) * cutoff
        out[method] = all(out[f"{method}_{k}"] for k in [*needed, control])
    out["broader"] = out["starts"] and out["starts_" + g["secondary"]]
    gaps = {k: sums[k]["starts"] - sums[k]["sample"] for k in needed}
    out["retained"] = all(v >= -g["tolerance"] * len(FAMILIES[k]) for k, v in gaps.items())
    out["starts_better"] = all(v >= g["gain"] * len(FAMILIES[k]) for k, v in gaps.items())
    out["sample_better"] = all(-v >= g["gain"] * len(FAMILIES[k]) for k, v in gaps.items())
    return out


def decisions(records, spec):
    require(set(records) == set(spec["models"]), "Missing trajectory")
    g = spec["gates"]
    sums = {}
    passes = {name: {} for name in (*VIEWS, "joint")}
    for seed, trace in records.items():
        require(set(trace) == set(map(str, spec["ages"])), "Missing age")
        sums[seed] = {}
        for age, rows in trace.items():
            require(set(rows) == set(CELLS), "Missing assignment")
            for name, methods in rows.items():
                require(set(methods) == set(spec["routes"]), "Missing method")
                for value in methods.values():
                    bits(value)
                if name == g["balanced"]:
                    require(methods["fixed_starts"] == methods["fixed_rows"], "Balanced identity failed")
            sums[seed][age] = {v: differences(rows, p) for v, p in VIEWS.items()}
        for view, results in passes.items():
            checks = [votes(age[v], g) for age in sums[seed].values() for v in VIEWS if view in (v, "joint")]
            for metric in checks[0]:
                results.setdefault(metric, [])
                if all(check[metric] for check in checks):
                    results[metric].append(seed)
    for results in passes.values():
        for seeds in results.values():
            seeds.sort()
    flags = {k: len(v) >= g["trajectories"] for k, v in passes["joint"].items()}
    return dict(sums=sums, passes=passes, passed=flags)
