"""Precommitted minima over assignments and presentation orders."""

from functools import reduce
from operator import and_
from pathlib import Path

from .pass_report import require
from .v68k_train import locked
from .v69d_rules import bits
from .v69g_rules import LOCK as PRIOR
from .v69g_rules import VIEWS
from .v69g_rules import design as previous
from .v69h_panels import CELLS, SKEW

PLAN = Path("reports/bi_liquid_v69h_plan.json")
LOCK = "81ce71690502852fec6fe150ee1ac3dbde0143fcaff612d3306f03168e93b788"


def design():
    s = locked(PLAN, LOCK)
    prior = previous()
    keys = ("reader", "models", "ages", "depth", "gain", "training_targets", "schedule")
    require(s["v69g_plan"] == PRIOR and all(s[k] == prior[k] for k in keys), "Cohort drift")
    require(tuple(s["cells"]) == CELLS and len(s["orders"]) == 5, "Assignment drift")
    return s


def summary(orders, prefix):
    """Neither method chooses the assignment used to measure the other's minimum."""
    result = {}
    for arm in ("rows", "starts"):
        key = prefix + arm
        minima = {}
        worst = {}
        gaps = []
        masks = []
        for order, cells in orders.items():
            values = {c: cells[c][key]["groups"] for c in SKEW}
            minima[order] = min(values.values())
            worst[order] = [c for c in SKEW if values[c] == minima[order]]
            gaps.append(min(values["411"], values["141"]) - values["114"])
            masks.extend(bits(cells[c][key]) for c in SKEW)
        result[arm] = dict(
            floor=min(minima.values()),
            minima=minima,
            worst=worst,
            third_gap=min(gaps),
            intersection=reduce(and_, masks).bit_count(),
        )
    a, b = result["starts"], result["rows"]
    result["gain"] = a["floor"] - b["floor"]
    result["least_gain"] = min(a["minima"][k] - b["minima"][k] for k in orders)
    result["balanced"] = min(
        v["222"][prefix + "starts"]["groups"] - v["222"][prefix + "rows"]["groups"] for v in orders.values()
    )
    return result


def votes(row, gates):
    floor = row["gain"] >= gates["gain"]
    consistent = row["least_gain"] >= gates["gain"]
    safe = row["balanced"] >= -gates["tolerance"]
    return dict(
        floor=floor,
        consistent=consistent,
        balanced=safe,
        reliable=floor and consistent and safe,
        rows_third=row["rows"]["third_gap"] >= gates["gain"],
        starts_third=row["starts"]["third_gap"] >= gates["gain"],
    )


def decisions(records, spec):
    require(set(records) == set(spec["models"]), "Incomplete cohort")
    passes = {name: {} for name in (*VIEWS, "joint")}
    comparisons = {}
    for seed, trace in records.items():
        require(set(trace) == set(map(str, spec["ages"])), "Missing age")
        comparisons[seed] = {}
        for age, orders in trace.items():
            require(set(orders) == set(spec["orders"]), "Missing order")
            for cells in orders.values():
                require(set(cells) == set(CELLS), "Missing assignment")
                for panel in cells.values():
                    require(set(panel) == set(spec["routes"]), "Missing route")
                    for score in panel.values():
                        bits(score)
                control = cells["222"]
                require(control["fixed_rows"] == control["fixed_starts"], "Balanced identity failed")
            comparisons[seed][age] = {view: summary(orders, p) for view, p in VIEWS.items()}
        for name, group in passes.items():
            tests = [
                votes(age[v], spec["gates"])
                for age in comparisons[seed].values()
                for v in VIEWS
                if name in (v, "joint")
            ]
            for criterion in tests[0]:
                group.setdefault(criterion, [])
                if all(t[criterion] for t in tests):
                    group[criterion].append(seed)
    for group in passes.values():
        for keys in group.values():
            keys.sort()
    return dict(
        comparisons=comparisons,
        passes=passes,
        passed={k: len(v) >= spec["gates"]["trajectories"] for k, v in passes["joint"].items()},
    )
