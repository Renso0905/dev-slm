"""Validate measured arms and separate bank preservation, extra compute and depth training."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .bundle_v49 import ENTRIES, SEEDS
from .pass_checkpoints import SEED, STAGES
from .pass_eval import LONG, STARTS
from .pass_guard import RANK
from .pass_route import SAMPLE
from .pass_train import ARMS, BATCH, LR, PHASES, ROWS, WIDTH, folder, schedule
from .pass_transfer import START
from .v5_memory import N
from .v5_reader import PANELS
from .v5_report import MEMORY, SAFETY, counts, valid_positive
from .v5_train import LIMIT

ORDINARY = ("control", "variable")
LONG_MODES = ("stock4", "stock8", "wide4", "wide8", "route")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def correct(passed, keys):
    require(set(passed) == set(keys), "Unexpected panels")
    for hits in passed.values():
        require(hits == sorted(set(hits)) and all(type(i) is int and 0 <= i < N for i in hits), "Invalid hits")
    return {key: len(hits) for key, hits in passed.items()}


def shorter(record, d):
    require(record["passes"] == {str(d): 8 * N}, "Wrong actual pass count")
    scores = correct(record["passed"], (*PANELS, "single"))
    valid_positive(*record["seconds"].values())
    return dict(
        scores=scores,
        three=sum(scores[k] for k in PANELS),
        safety=counts(record["safety"], SAFETY),
        seconds=round(sum(record["seconds"].values()), 5),
    )


def mixed(record, fp, short, long):
    require(
        record["fingerprint"] == fp and (record["four"], record["eight"]) == (8 * SAMPLE, 4 * SAMPLE), "Wrong mixed run"
    )
    for k in (*PANELS, "single", *LONG):
        group = long if k in LONG else short
        require(record["passed"][k] == [i for i in group["passed"][k] if i < SAMPLE], "Mixed results differ")
    valid_positive(record["seconds"])
    return record["seconds"]


def collect(here, phase, seed, arm, ref):
    def part(name):
        return read(here / f"{arm}.{name}json")

    row = part("")
    fp = row["fingerprint"]
    require((row["arm"], row["phase"], row["seed"]) == (arm, phase, seed), "Run mismatch")
    require((row["stream"], row["held"]) == (ref["train"], ref["held"]), "Unexpected corpus")
    require(row["initial"] == ref["runs"]["frozen"][SEEDS.index(seed)]["fingerprint"], "Wrong parent")
    require(
        row["entries"] == ENTRIES <= LIMIT and (fp == row["initial"]) == (arm == "frozen"),
        "Snapshot or budget mismatch",
    )
    valid_positive(row["nll"]["4"], row["nll"]["8"])
    if arm != "frozen":
        protect, variable = ARMS[arm]
        require(row["depths"] == list(schedule(variable)) and sum(row["depths"]) == 256, "Depth mismatch")
        require(row["active"] == (468448 if protect else 2009665), "Wrong optimization mask")
        require(row["before"] == read(here / "frozen.json")["after"], "Wrong initial tensors")
        require(
            (row["before"]["outside"] == row["after"]["outside"]) == protect
            and row["before"]["core"] != row["after"]["core"],
            "Wrong parameter changes",
        )
        valid_positive(row["peak_bytes"], row["seconds"])
    out = {k: v for k, v in row.items() if k not in ("phase", "arm", "depths", "stream", "held", "before")}
    answers, bank = part("answers."), part("memory.")
    require(
        (answers["phase"], answers["start"], answers["fingerprint"], bank["fingerprint"])
        == (phase, STARTS[phase], fp, fp),
        "Unmatched evaluation",
    )
    out["memory"] = counts(bank["checks"], MEMORY)
    out["short"] = {str(d): shorter(answers["short"][str(d)], d) for d in (4, 8)}
    out["long"] = {}
    for mode in LONG_MODES:
        result = answers["long"][mode]
        require(result["passes"] == (4 if mode.endswith("4") else 8), "Wrong long depth")
        valid_positive(result["seconds"])
        out["long"][mode] = dict(scores=correct(result["passed"], LONG), seconds=result["seconds"])
    wide = answers["long"]["wide8"]
    require(wide["passed"] == answers["long"]["route"]["passed"], "Route failed")
    if arm in (*ORDINARY, "frozen"):
        out["mixed_seconds"] = mixed(part("mixed."), fp, answers["short"]["4"], wide)
        if phase == "confirm":
            transfer = part("transfer.")
            require(transfer["fingerprint"] == fp and transfer["start"] == START, "Unmatched transfer")
            out["transfer"] = {}
            for mode in ("4", "8", "route"):
                r = transfer["results"][mode]
                expected = {"5": 2 * N, "6": 2 * N} if mode == "route" else {mode: 4 * N}
                require(r["histogram"] == expected, "Invalid transfer passes")
                valid_positive(r["seconds"])
                out["transfer"][mode] = dict(scores=correct(r["passed"], ("5", "6")), seconds=r["seconds"])
    if arm in ORDINARY:
        g, s = part("guard."), part("session.")
        require(g["fingerprint"] == fp and g["guard"] == s["fingerprint"] and g["rank"] == RANK, "Wrong guard")
        require(g["entries"] == ENTRIES + g["extra"] <= LIMIT and g["extra"] > 0, "Guard size")
        valid_positive(g["setup"], g["seconds"], *s["read_ms"].values())
        counts(g["checks"], MEMORY)
        out["guard"] = dict(
            **g,
            short=shorter(s["short"], 4),
            read_ms=s["read_ms"],
            mixed_seconds=mixed(s["mixed"], g["guard"], s["short"], wide),
        )
    return out


def long_total(r, mode):
    return sum(r["long"][mode]["scores"].values())


def advantage(candidate, baseline):
    if not len(candidate) == len(baseline) == len(SEEDS):
        raise ValueError("Incomplete seeds")
    at_eight = [long_total(r, "wide8") - long_total(b, "wide8") for r, b in zip(candidate, baseline, strict=True)]

    def gain(rows):
        return sum(long_total(r, "wide8") - long_total(r, "wide4") for r in rows)

    threshold = 0.02 * len(LONG) * N * len(SEEDS)
    passed = (
        gain(candidate) >= threshold
        and sum(at_eight) >= threshold
        and gain(candidate) > gain(baseline)
        and min(at_eight) >= 0
        and sum(x > 0 for x in at_eight) >= 2
    )
    return dict(passed=passed, per_seed=at_eight, within=gain(candidate), interaction=gain(candidate) - gain(baseline))


def gate(rows, arm, guard=False):
    protect, variable = ARMS[arm]
    candidate = rows[arm]
    base = rows["variable" if variable else "control"]
    failures = {"bank": [], "safety": [], "short": []}
    for r, b, f in zip(candidate, base, rows["frozen"], strict=True):
        require(r["seed"] == b["seed"] == f["seed"], "Unpaired seed")
        bank = r["guard"]["checks"] if guard else r["memory"]
        short = r["guard"]["short"] if guard else r["short"]["4"]
        old = f["short"]["4"]
        if any(bank[k] < max(b["memory"][k], f["memory"][k]) for k in MEMORY):
            failures["bank"].append(r["seed"])
        if any(short["safety"][k] < max(b["short"]["4"]["safety"][k], old["safety"][k]) for k in SAFETY):
            failures["safety"].append(r["seed"])
        if short["three"] < old["three"] or short["scores"]["single"] < old["scores"]["single"]:
            failures["short"].append(r["seed"])

    def nll(rs):
        return mean(r["nll"]["4"] for r in rs)

    ratio = nll(candidate) / nll(base)
    ok = not any(failures.values()) and ratio <= 1.01
    outcome = dict(failures=failures, nll_ratio=round(ratio, 6), protected=ok)
    if variable:
        fixed = rows["protect" if protect else "control"]
        comparison = advantage(candidate, fixed)
        outcome["learned"] = comparison
        ok = ok and comparison["passed"] and nll(candidate) <= 1.01 * nll(fixed)
    return dict(**outcome, passes=ok)


def compile_study(base):
    prior = read(Path("reports/bi_liquid_v5.json"))
    out = dict(
        seeds=SEEDS,
        targets=ROWS * WIDTH,
        lr=LR,
        batch=BATCH,
        worlds=N,
        schedules={k: schedule(v[1]) for k, v in ARMS.items()},
    )
    for phase, key in zip(PHASES, ("screen", "confirmation"), strict=True):
        ref = prior[key]
        rows = {a: [collect(folder(base, phase, s), phase, s, a, ref) for s in SEEDS] for a in ("frozen", *ARMS)}
        decisions = {a: gate(rows, a) for a in ("protect", "variable", "both")}
        decisions.update({f"guard_{a}": gate(rows, a, True) for a in ORDINARY})
        out[phase] = dict(stream=ref["train"], held=ref["held"], start=STARTS[phase], runs=rows, decisions=decisions)
    out["eligible"] = [k for k in out["screen"]["decisions"] if all(out[p]["decisions"][k]["passes"] for p in PHASES)]
    out["audit"] = []
    for arm in ORDINARY:
        for step in STAGES:
            row = read(folder(base, "confirm", SEED) / f"{arm}.{step}.audit.json")
            require(
                (row["arm"], row["seed"], row["step"]) == (arm, SEED, step) and ENTRIES < row["entries"] <= LIMIT,
                "Audit mismatch",
            )
            for item in ("plain", "guarded"):
                counts(row[item], MEMORY)
            valid_positive(row["plain_seconds"], row["guarded_seconds"])
            out["audit"].append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = compile_study(args.base)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print("Eligible", report["eligible"])
