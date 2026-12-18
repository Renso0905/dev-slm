"""Read committed development summaries only. No inference, policy changes or training."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from dev_slm.train import telemetry
from tools.phase5k import REPORT, SPEC, contract, pinned

# An operational result includes the library's existing search policy.
CONTRASTS = {
    "communication": ("transfer/wording", "transfer/renamed", "transfer/local_0", "transfer/local_8"),
    "information_access": ("primary/original", "evidence/supplied", "transfer/keyword"),
    "missing_information": ("evidence/none", "evidence/irrelevant", "evidence/missing", "evidence/conflict"),
    "function_change": (
        "function/direct",
        "function/paired",
        "function/reverse",
        "function/revalue_pair",
        "function/revalue_reverse",
        "function/irrelevant",
    ),
}
SETS = (
    "primary",
    "goal_use",
    "binding_2",
    "binding_5",
    "inverse_time",
    "inverse_rank",
    "inverse_space",
    "links_2",
    "links_3",
    "function",
    "bridge",
    "analogy",
    "perspective",
)


def successes(rate, n):
    if (
        type(rate) not in (int, float)
        or not 0 <= rate <= 1
        or not math.isclose(rate * n, round(rate * n), abs_tol=1e-9)
    ):
        raise ValueError("Invalid empirical proportion")
    return round(rate * n)


def acquisition(row, spec):
    a = spec["acquisition"]
    n = spec["evaluation"]["development_per_domain"]
    doses = a["doses"]
    if any(set(row[k]) != set(map(str, doses)) for k in ("detail", "accuracy", "complete")):
        raise ValueError("Incomplete demonstration curve")
    actions, pairs = {}, {}
    for d in doses:
        key = str(d)
        detail = row["detail"][key]
        if (
            detail["families"] != n
            or detail["actions"] != 2 * n
            or detail["identifiable"] is not (d >= a["identifiable_from"])
        ):
            raise ValueError("Wrong demonstration denominator or identifiability")
        actions[d] = successes(row["accuracy"][key], 2 * n)
        pairs[d] = successes(row["complete"][key], n)
        # Each family contributes zero, one or two successful orders.
        if not 2 * pairs[d] <= actions[d] <= n + pairs[d]:
            raise ValueError("Impossible paired success count")

    def sustained(start):
        return next(
            (
                d
                for d in doses
                if d >= start
                and all(actions[j] * 100 >= a["sustained_action_percent"] * 2 * n for j in doses if j >= d)
            ),
            None,
        )

    original = sustained(1)
    if row["sustained_80"] != (original or "over 16") or row["criterion_identifiable"] is not (
        original >= a["identifiable_from"] if original else None
    ):
        raise ValueError("Inconsistent original dose criterion")
    return dict(
        legacy=row["sustained_80"],
        identifiable_sustained_80=sustained(a["identifiable_from"]),
        actions_correct=actions,
        actions=2 * n,
        both_correct=pairs,
        families=n,
    )


def panel(report, spec):
    e = spec["evaluation"]
    domains = e["domains"]
    n = len(domains) * e["development_per_domain"]
    if (
        report["metric_version"] != e["metric"]
        or set(report["acquisition"]) != set(domains)
        or set(report["domain_complete"]) != set(domains)
        or report["worlds"] != n
        or report["decisions"] != 4 * n
        or report["goal_decisions"] != 8 * n
        or report["joint_decisions"] != 12 * n
        or report["draws"] != e["bootstrap_draws"]
    ):
        raise ValueError("Expected a complete 5i.1 development battery")
    for rate in report["domain_complete"].values():
        successes(rate, e["development_per_domain"])
    if not math.isclose(mean(report["domain_complete"].values()), report["macro_complete"]):
        raise ValueError("Inconsistent domain mean")

    def measure(section, k, expected=n):
        entry = report[section][k]
        if entry["n"] != expected:
            raise ValueError("Wrong family count")
        successes(entry["rate"], expected)
        return entry["rate"]

    metrics = {name: {key: measure("variants", key) for key in keys} for name, keys in CONTRASTS.items()}
    gap = 100 * (metrics["information_access"]["evidence/supplied"] - metrics["information_access"]["primary/original"])
    retrieval = report["retrieval"]
    if not math.isclose(gap, retrieval["supplied_minus_normal_pp"], abs_tol=1e-8):
        raise ValueError("Inconsistent retrieval gap")
    for k in ("full_at_decision", "ever_found"):
        measure("retrieval", k, 4 * n)
    return dict(
        worlds=n,
        joint=report["macro_complete"],
        by_domain=report["domain_complete"],
        contrasts=metrics,
        complete={k: measure("complete_sets", k) for k in SETS},
        revision_pairs={k: measure("both_correct", k) for k in ("binding", "goal", "order")},
        retrieval=retrieval,
        uncertainty=report["uncertainty"],
        cost=report["cost"],
        acquisition={k: acquisition(report["acquisition"][k], spec) for k in domains},
    )


def trajectory(root, chain):
    spec = json.loads(SPEC.read_bytes())
    pins = contract(spec)
    if pins != json.loads(REPORT.read_bytes())["pins"]:
        raise ValueError("Design or implementation changed")
    updates = spec["pilot"]["updates"]
    proof = telemetry.evidence(root, updates[-1])
    if proof["mode"] != "live" or proof["chain"] != chain:
        raise ValueError("Wrong development journal")
    panels = {}
    for u in updates:
        file = f"battery-{u}.json"
        data = pinned(root / "reviews" / file, proof["reviews"][file])
        panels[u] = panel(data, spec)
    first, last = panels[updates[0]], panels[updates[-1]]

    def paired_rate(p):
        return mean(
            row["both_correct"][d] / row["families"]
            for row in p["acquisition"].values()
            for d in spec["acquisition"]["doses"]
            if d >= spec["acquisition"]["identifiable_from"]
        )

    return dict(
        scope="development only",
        navigation_policy="fixed library search",
        learned_navigation=None,
        design=pins["spec"],
        journal=chain,
        panels=panels,
        joint_change_pp=100 * (last["joint"] - first["joint"]),
        both_orders_change_pp=100 * (paired_rate(last) - paired_rate(first)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--journal-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(trajectory(args.root, args.journal_sha256), indent=2, allow_nan=False))
