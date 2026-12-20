"""Join development runs only after checking streams, budgets, weights and panels."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .autonomy import ARMS, COST, DEPTHS, depths, read
from .bundle_v49 import SEEDS
from .core_pilot import estimate
from .nextlat_v49 import WIDTH, digest
from .pass_report import require
from .pass_train import PHASES, folder
from .reasoning_depth import START, N
from .reasoning_panels import KINDS, SUPPORTED
from .supplied import load
from .v5_report import MEMORY, counts, valid_positive
from .v5_train import BATCH, LIMIT, ROWS, budget, data

QUESTIONS = ("single", "fork", "5", "6")
POLICIES = (
    "4",
    "8",
    "12",
    "route",
    "learned",
    "no_cursor",
    "plain",
    "zero_core",
    "entry_only",
    "zero_prompt",
    "zero_suffix",
    "learned_no_cursor",
)


def check_panel(key, panel):
    first, hits, hist = panel["first"], panel["pairs"], panel["depths"]
    require(hits == sorted(set(hits)) and set(hits) <= set(range(N)), "Bad paired hits")
    require(2 * len(hits) <= first <= 2 * N and sum(hist.values()) == 2 * N, "Inconsistent denominator")
    require(all(int(k) in DEPTHS and type(v) is int and v > 0 for k, v in hist.items()), "Bad exits")
    if key not in ("route", "learned", "learned_no_cursor"):
        require(hist == {key if key.isdigit() else "8": 2 * N}, "Wrong fixed depth")
    return dict(first=first, pairs=len(hits), depths=hist)


def collect(root, base, phase, seed, arm, stream, held):
    here = folder(base, phase, seed)
    model, head, info = read(root, here, seed, arm)
    measured = json.loads((here / f"{arm}.depth.json").read_text())
    other = json.loads((here / f"{arm}.abilities.json").read_text())
    require(info["phase"] == phase and info["stream"] == stream and info["held"] == held, "Unmatched split")
    require(
        info["cost"] == COST and info["policy_batches"] == 8 and info["sizes"] == budget(model, head), "Wrong budget"
    )
    valid_positive(*info["nll"].values(), info["seconds"], info["peak_bytes"])
    require(
        info["fingerprint"] == measured["model"] == other.pop("model") and info["policy"] == measured["policy"],
        "Wrong model or policy",
    )
    require(info["sizes"]["total"] < measured["entries"] <= LIMIT, "Guard outside budget")
    panels = measured["panels"]
    panels.update(other.pop("followup"))
    require(
        set(panels) == set(POLICIES) and all(set(p) == set(QUESTIONS) for p in panels.values()), "Missing intervention"
    )
    panels = {k: {q: check_panel(k, v) for q, v in p.items()} for k, p in panels.items()}
    for kind in KINDS:
        evidence = other["uncertainty"][kind]
        require(0 <= evidence["answerability_brier"] <= 1, "Bad probability")
        for mode in ("raw", "confidence", "unique"):
            counts(evidence["modes"][mode], dict(correct=N, abstain=N, malformed=N))
    for k in ("context", "inverse", "new_verbs", "entities", "diamond"):
        counts(other["transfer"][k], dict(full=N, plain=N))
    for name in ("free", "explicit", "assembled"):
        g = other["generation"][name]
        counts(g, dict(exact=2 * N, pairs=N, color=2 * N, item=2 * N, terminated=2 * N, early=2 * N))
        require(2 * g["pairs"] <= g["exact"] <= min(g["color"], g["item"], g["terminated"]), "Bad phrase counts")
    metrics = {k: info[k] for k in ("initial", "fingerprint", "policy", "nll", "peak_bytes", "seconds")}
    return dict(**metrics, entries=measured["entries"], bank=counts(measured["bank"], MEMORY), depth=panels, **other)


def pool(rows):
    depth = {}
    for key in POLICIES:
        panels = [r["depth"][key] for r in rows]
        passes = sum(int(d) * n for p in panels for q in p.values() for d, n in q["depths"].items())
        depth[key] = dict(
            first=sum(q["first"] for p in panels for q in p.values()),
            pairs=sum(q["pairs"] for p in panels for q in p.values()),
            long=sum(p[q]["pairs"] for p in panels for q in ("5", "6")),
            mean_passes=round(passes / (len(rows) * len(QUESTIONS) * 2 * N), 3),
        )
    evidence = {}
    for mode in ("raw", "confidence", "unique"):
        evidence[mode] = {
            label: sum(r["uncertainty"][k]["modes"][mode]["correct"] for r in rows for k in kinds)
            for label, kinds in (("answered", SUPPORTED), ("rejected", KINDS[len(SUPPORTED) :]))
        }
    return dict(
        memory_at_ceiling=all(r["bank"] == MEMORY for r in rows),
        median_seconds=median(r["seconds"] for r in rows),
        median_peak=median(r["peak_bytes"] for r in rows),
        mean_nll7=round(mean(r["nll"]["7"] for r in rows), 5),
        depth=depth,
        evidence=evidence,
        transfer={
            k: {a: sum(r["transfer"][k][a] for r in rows) for a in ("full", "plain")} for k in rows[0]["transfer"]
        },
        generation={k: sum(r["generation"][k]["exact"] for r in rows) for k in rows[0]["generation"]},
    )


def report(tok, cache, root, base):
    runs = {}
    for phase in PHASES:
        stream, held = (digest(t) for t in data(tok, cache, phase))
        arms = {}
        for arm in ARMS:
            rows = {s: collect(root, base, phase, s, arm, stream, held) for s in SEEDS}
            arms[arm] = dict(summary=pool(list(rows.values())), seeds=rows)
        runs[phase] = dict(start=START[phase], stream=stream, held=held, arms=arms)
    return dict(
        worlds_per_panel=N,
        positions=ROWS * WIDTH,
        policy_positions=8 * BATCH * WIDTH,
        cost=COST,
        core_passes={a: sum(depths(a, SEEDS[0])) for a in ARMS},
        pilot_estimate=estimate(),
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "base", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = report(load(a.tokenizer), a.cache, a.root, a.base)
    for phase, run in result["runs"].items():
        for arm, record in run["arms"].items():
            print(phase, arm, record["summary"])
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
