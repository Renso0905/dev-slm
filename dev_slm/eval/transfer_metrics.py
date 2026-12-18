"""World-level metrics. No conditioning on a correct answer in the primary denominator."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

import numpy as np

from dev_slm.eval.world_probes import DOSES, GOAL_EDITS, PRIMARY, UNKNOWN

SHORTCUTS = ("first", "frequent", "lexical", "nearest", "group")


def answerable(row):
    if row["expected"] == UNKNOWN or row["family"] == "preference":
        return False
    return row["family"] not in ("acquisition", "acquisition_reverse") or int(row["variant"]) >= 2


def _rate(values):
    values = list(values)
    return {"n": len(values), "rate": float(mean(values)) if values else None}


def _accuracy(rows):
    return _rate(row["correct"] for row in rows)


def _interval(values):
    return [float(q) for q in np.quantile(values, [0.025, 0.975])]


def _primary(groups, seed, draws):
    """Resample whole worlds within domain, keeping both conditions paired."""
    by_domain = defaultdict(list)
    pairs = defaultdict(list)
    for (domain, _), group in groups.items():
        main = group["primary"]
        if set(main) != set(PRIMARY):
            raise ValueError("Incomplete primary world")
        fixed = group["goal_use"]
        if set(fixed) != {f"{kind}_{j}" for kind in GOAL_EDITS for j in (0, 1)}:
            raise ValueError("Incomplete goal-use diagnostic")
        normal_ok = all(row["correct"] for row in main.values())
        goal_ok = all(row["correct"] for row in fixed.values())
        by_domain[domain].append(
            [normal_ok and goal_ok]
            + [all(row["shortcuts"][key] for row in (*main.values(), *fixed.values())) for key in SHORTCUTS]
        )
        for variant in PRIMARY[1:]:
            pairs[variant].append(main["original"]["correct"] and main[variant]["correct"])
    rng = np.random.default_rng(seed)
    samples = np.zeros((draws, 1 + len(SHORTCUTS)))
    rates = {}
    for d in sorted(by_domain):
        outcomes = np.array(by_domain[d], dtype=float)
        n = len(outcomes)
        for start in range(0, draws, 256):
            idx = rng.integers(n, size=(min(256, draws - start), n))
            samples[start : start + len(idx)] += outcomes[idx].mean(axis=1) / len(by_domain)
        rates[d] = outcomes.mean(axis=0)
    overall = np.array(list(rates.values())).mean(axis=0)
    # Re-select the strongest shortcut in each paired draw.
    paired = samples[:, 0] - samples[:, 1:].max(axis=1)
    return {
        "worlds": len(groups),
        "decisions": 4 * len(groups),
        "joint_decisions": (4 + 2 * len(GOAL_EDITS)) * len(groups),
        "goal_decisions": 2 * len(GOAL_EDITS) * len(groups),
        "macro_complete": float(overall[0]),
        "domain_complete": {d: float(r[0]) for d, r in rates.items()},
        "worst_domain": min(float(r[0]) for r in rates.values()),
        "complete_ci95": _interval(samples[:, 0]),
        "draws": draws,
        "shortcut_complete": dict(zip(SHORTCUTS, overall[1:].tolist(), strict=True)),
        "paired_gap_ci95": _interval(paired),
        "both_correct": {k: _rate(v) for k, v in pairs.items()},
    }


def summarize(rows: list[dict], *, draws=10_000, seed=1701) -> dict:
    if not rows or draws < 1:
        raise ValueError("An evaluation needs complete worlds and bootstrap draws")
    groups = defaultdict(lambda: defaultdict(dict))
    families = defaultdict(list)
    variants = defaultdict(list)
    for r in rows:
        family = r["family"]
        bucket = groups[(r["domain"], r["world"])][family]
        if r["variant"] in bucket:
            raise ValueError("Duplicate trial")
        bucket[r["variant"]] = r
        families[family].append(r)
        variants[(family, r["variant"])].append(r)

    result = _primary(groups, seed, draws)
    result["trial_accuracy"] = {name: _accuracy(records) for name, records in families.items()}
    result["variants"] = {f"{name}/{v}": _accuracy(records) for (name, v), records in variants.items()}
    result["complete_sets"] = {
        name: _rate(all(r["correct"] for r in group[name].values()) for group in groups.values() if name in group)
        for name in families
        if name not in ("preference", "acquisition", "acquisition_reverse", "evidence")
    }
    result["operational_complete"] = result["complete_sets"]["primary"]
    result["goal_complete"] = result["complete_sets"]["goal_use"]
    primary = families["primary"]
    has_support = [r for r in primary if r["support_at_decision"]]
    ranked = [r for r in primary if r["rank_correct"] is not None]
    result["retrieval"] = {
        "full_at_decision": _rate(r["support_at_decision"] for r in primary),
        "ever_found": _rate(r["support_ever"] for r in primary),
        "given_full_support": _accuracy(has_support),
        "ranking": _rate(r["rank_correct"] for r in ranked),
        "expression_gap_pp": 100 * mean(int(r["rank_correct"]) - int(r["correct"]) for r in ranked) if ranked else None,
    }
    result["response_diagnostics"] = {}
    for (name, variant), items in variants.items():
        attempts = [r for r in items if answerable(r)]
        result["response_diagnostics"][f"{name}/{variant}"] = dict(
            free=_accuracy(items),
            ranked=_rate(r["rank_correct"] for r in items if r["rank_correct"] is not None),
            invalid=_rate(r["action"] is None for r in items),
            false_abstention=_rate(r["action"] == UNKNOWN for r in attempts),
            wrong_choice=_rate(r["action"] not in (None, UNKNOWN) and not r["correct"] for r in attempts),
            mean_calls=float(mean(r["search_calls"] for r in items)),
        )
    gaps = [
        int(g["evidence"]["supplied"]["correct"]) - int(g["primary"]["original"]["correct"])
        for g in groups.values()
        if "supplied" in g.get("evidence", {})
    ]
    if gaps:
        result["retrieval"]["supplied_minus_normal_pp"] = 100 * mean(gaps)
    resolved = [r for r in rows if answerable(r)]
    result["metric_version"] = "5i.1"
    result["previous_false_abstention"] = _rate(
        r["action"] == UNKNOWN for r in rows if r["expected"] != UNKNOWN and r["family"] != "acquisition"
    )
    uncertain = [r for r in rows if r["expected"] == UNKNOWN and r["family"] != "preference"]
    attempts = [r for r in resolved if r["action"] not in (None, UNKNOWN)]
    result["uncertainty"] = {
        "appropriate_abstention": _accuracy(uncertain),
        "false_abstention": _rate(r["action"] == UNKNOWN for r in resolved),
        "invalid": _rate(r["action"] is None for r in rows),
        "coverage": _rate(r["action"] not in (None, UNKNOWN) for r in resolved),
        "accuracy_when_attempted": _accuracy(attempts),
    }
    if "function" in families:
        result["transfer_given_direct"] = _rate(
            all(r["correct"] for r in g["function"].values())
            for g in groups.values()
            if g["function"]["direct"]["correct"]
        )
        result["prior_action_counts"] = {
            str(a): sum(r["action"] == a for r in families["preference"])
            for a in sorted({r["action"] for r in families["preference"]}, key=str)
        }
    if "acquisition" in families:
        result["acquisition"] = {}
        for d in sorted(result["domain_complete"]):
            worlds = [g for (name, _), g in groups.items() if name == d]
            accuracy, complete, detail = {}, {}, {}
            for dose in map(str, DOSES):
                pairs = [(g["acquisition"][dose], g["acquisition_reverse"][dose]) for g in worlds]
                accuracy[dose] = float(mean(r["correct"] for pair in pairs for r in pair))
                complete[dose] = float(mean(a["correct"] and b["correct"] for a, b in pairs))
                actions = [r for pair in pairs for r in pair]
                detail[dose] = dict(
                    identifiable=int(dose) >= 2,
                    actions=len(actions),
                    families=len(pairs),
                    invalid=sum(r["action"] is None for r in actions),
                    abstained=sum(r["action"] == UNKNOWN for r in actions),
                    guesses=_accuracy([r for r in actions if r["action"] not in (UNKNOWN, None)]),
                )
            curve = list(accuracy.values())
            criterion = next((n for i, n in enumerate(DOSES) if n and min(curve[i:]) >= 0.8), None)
            result["acquisition"][d] = dict(
                accuracy=accuracy,
                detail=detail,
                criterion_identifiable=criterion >= 2 if criterion else None,
                complete=complete,
                sustained_80=next((n for i, n in enumerate(DOSES) if n and min(curve[i:]) >= 0.8), "over 16"),
            )
    names = [r for r in rows if r["family"].startswith("binding_")]
    result["name_accuracy_by_ids"] = {
        str(k): _accuracy(r for r in names if r["answer_ids"] == k) for k in sorted({r["answer_ids"] for r in names})
    }
    result["cost"] = {
        k: sum(r[k] for r in rows)
        for k in ("search_calls", "source_ids", "repeated_ids", "index_seconds", "seconds", "index_bytes")
    }
    result["cost"]["unique_ids"] = result["cost"]["source_ids"] - result["cost"]["repeated_ids"]
    result["cost"]["mean_seconds"] = result["cost"]["seconds"] / len(rows)
    result["cost"]["trials"] = len(rows)
    result["cost"]["rank_diagnostics"] = len([r for r in rows if r["rank_correct"] is not None])
    result["development_criteria"] = {
        "primary": result["macro_complete"] >= 0.70
        and result["worst_domain"] >= 0.60
        and result["paired_gap_ci95"][0] > 0,
        "adequate_world_count": all(sum(key[0] == d for key in groups) >= 128 for d in result["domain_complete"])
        and len(result["domain_complete"]) == 4,
    }
    if "function" in families:
        rates = result["complete_sets"]
        inverse = [rates[f"inverse_{kind}"]["rate"] for kind in ("rank", "space", "time")]
        result["development_criteria"].update(
            direct_binding=rates["binding_2"]["rate"] >= 0.90 and rates["binding_5"]["rate"] >= 0.80,
            inverse=min(inverse) >= 0.8,
            two_link=rates["links_2"]["rate"] >= 0.7,
            functional=rates["function"]["rate"] >= 0.7,
            uncertainty=result["uncertainty"]["appropriate_abstention"]["rate"] >= 0.8
            and result["uncertainty"]["false_abstention"]["rate"] <= 0.1,
        )
    return result
