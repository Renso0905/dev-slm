"""Paired full-trajectory votes for repeated versus diverse demonstrations."""

import json
from pathlib import Path

from .pass_report import require
from .v68k_train import locked
from .v69d_rules import bits
from .v69e import LOCK as PRIOR
from .v69e import design as previous
from .v69f_panels import MATCHES, READS, STARTS

PLAN = Path("reports/bi_liquid_v69f_plan.json")
LOCK = "554d774cb358bb50bde34c2d07c82f870890e2c766eb2f391af2d57ba31c10a2"
VIEWS = ("lookup", "corrected", "fixed")


def design():
    spec = locked(PLAN, LOCK)
    prior = previous()
    require(
        spec["v69e_plan"] == PRIOR
        and all(
            spec[k] == prior[k] for k in ("models", "ages", "reader", "schedule", "gain", "depth", "training_targets")
        ),
        "Cohort drift",
    )
    for k, v in (("matches", MATCHES), ("reads", READS), ("starts", STARTS)):
        require(spec[k] == json.loads(json.dumps(v)), "Role drift")
    return spec


def effects(counts):
    one, repeat, two, three = (counts[name] for name in READS)
    return dict(
        total=three - one, repetition=repeat - one, diversity=three - repeat, second=two - repeat, third=three - two
    )


def votes(delta, cut):
    rep, div = delta["repetition"], delta["diversity"]
    advantage = delta["total"] >= cut
    result = {k: v >= cut for k, v in delta.items()}
    result.update({k + "_negative": v <= -cut for k, v in delta.items()})
    result.update(
        diversity_dominant=advantage and div >= cut and div - rep >= cut,
        repetition_dominant=advantage and rep >= cut and rep - div >= cut,
        shared=div >= cut and rep >= cut,
    )
    return result


def decide(evidence, gates):
    cut = gates["groups"]
    passed = {}
    for view in (*VIEWS, "joint"):
        views = VIEWS if view == "joint" else (view,)
        qualified = {}
        for seed, trace in evidence.items():
            checks = [votes(row[v], cut) for row in trace.values() for v in views]
            for name in checks[0]:
                qualified.setdefault(name, [])
                if all(test[name] for test in checks):
                    qualified[name].append(seed)
        passed[view] = {k: sorted(v) for k, v in qualified.items()}
    joint = passed["joint"]
    conclusion = "unresolved"
    if len(joint["total"]) >= gates["trajectories"]:
        for name in ("diversity_dominant", "repetition_dominant", "shared"):
            if len(joint[name]) >= gates["trajectories"]:
                conclusion = name
                break
    return dict(passes=passed, conclusion=conclusion)


def decisions(records, spec):
    require(set(records) == set(spec["models"]), "Incomplete cohort")
    deltas = {}
    for seed, trace in records.items():
        require(set(trace) == set(map(str, spec["ages"])), "Missing age")
        deltas[seed] = {}
        for age, rows in trace.items():
            require(set(rows) == set(MATCHES), "Missing panel")
            for name, methods in rows.items():
                expected = set(spec["routes"]) | (set(READS) if name == "common" else set())
                require(set(methods) == expected, "Missing route")
                for value in methods.values():
                    bits(value)
            results = {m: effects({name: rows[name][m]["groups"] for name in READS}) for m in spec["routes"]}
            results["fixed"] = effects({name: rows["common"][name]["groups"] for name in READS})
            deltas[seed][age] = results
    return dict(deltas=deltas, **decide(deltas, spec["gates"]))
