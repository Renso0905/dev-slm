"""Verify every arm, export and denominator before publishing v4.9 development results."""

import argparse
import json
import math
from pathlib import Path

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import ARMS, ENTRIES, SEEDS, load_bundle
from .joint_v49 import FORMS, READERS
from .joint_v49 import START as JOINT_START
from .nextlat_v49 import BATCH, HOLDOUT, LR, STEPS, WEIGHT, WIDTH
from .public_v49 import verify
from .report_v419 import check, check_counts, summarize
from .report_v4110 import validate as validate_order
from .report_v4111 import validate as validate_transfer
from .score_v49 import SECTIONS, START, SUITE, ordered
from .score_v4110 import METRICS, WORLDS
from .supplied import load


def read(path):
    return json.loads(path.read_text())


def check_language(item, seed, arm, parent, fp, paired):
    if (item["arm"], item["seed"], item["initial"], item["fingerprint"], item["holdout"]) != (
        arm,
        seed,
        parent,
        fp,
        paired["holdout"],
    ):
        raise ValueError("Mismatched language scores")
    if item["evaluation"]["tokens"] != HOLDOUT * WIDTH:
        raise ValueError("Wrong held-out token count")
    train = item["training"]
    if arm == "v49":
        if train is not None or fp != parent:
            raise ValueError("Baseline changed")
    elif (train["steps"], train["stream"], train["targets"], train["aux_params"]) != (
        STEPS,
        paired["stream"],
        BATCH * STEPS * WIDTH,
        36_864 if arm == "nextlat" else 0,
    ):
        raise ValueError("Unmatched continuation budget or objective")


def check_scores(row, sizes):
    for key in SECTIONS:
        check(key, row[key])
    validate_transfer(row["transfer"])
    check_counts(row["multi"], ("strict", "early_stop", "first"), 12)
    if row["order"].keys() != sizes.keys():
        raise ValueError("Missing order results")
    for name, n in sizes.items():
        validate_order(row["order"][name], n)
    ownership = row["supplied"]["ownership"]
    check_counts({k: ownership[k] for k in ("constant", "all_six")}, ("constant", "all_six"), 120)
    if not 6 * ownership["all_six"] <= ownership["correct"] <= 600 + ownership["all_six"]:
        raise ValueError("Invalid assignment scores")
    for k in ("base", "no_evidence", "owner", "item", "missing_owner", "missing_item", "new_items", "no_liquid"):
        check_counts(row["supplied"]["panels"][k], ("correct", "valid", "abstain"), 120)
    teacher, box = row["senses"]["teacher_box"]
    if not all(0 <= 2 * row["senses"]["strict"] <= v <= 32 for v in (teacher, box)):
        raise ValueError("Invalid subject contrast")


def load_run(out, seed, arm, parent, paired, sizes):
    folder = out / str(seed)
    model = load_bundle(folder / f"{arm}.pt", arm=arm, parent=parent)
    if model.seed != seed:
        raise ValueError("Wrong export seed")
    fp = _fingerprint(model)
    lang = read(folder / f"{arm}.language.json")
    check_language(lang, seed, arm, parent, fp, paired)
    row = dict(language=lang)
    for name in SUITE:
        data = read(folder / f"{arm}.{name}.json")
        if (data["seed"], data["arm"], data["fingerprint"], data["section"], data["entries"]) != (
            seed,
            arm,
            fp,
            name,
            ENTRIES,
        ):
            raise ValueError("Mismatched panel")
        row[name] = data["scores"]
    check_scores(row, sizes)
    return row


def aggregate(rows):
    totals = summarize(rows)
    totals["language"] = {k: sum(r["language"]["evaluation"][k] for r in rows) / len(rows) for k in ("nll", "late_nll")}
    totals["order"] = {
        key: {
            level: {metric: sum(r["order"][key][level][metric] for r in rows) for metric in METRICS}
            for level in ("raw", "worlds")
        }
        for key in rows[0]["order"]
    }
    totals["multi"] = {k: sum(r["multi"][k] for r in rows) for k in rows[0]["multi"]}
    totals["senses"] = sum(r["senses"]["strict"] for r in rows)
    totals["transfer"] = {k: sum(r["transfer"][k]["strict"] for r in rows) for k in rows[0]["transfer"]}
    totals["ownership"] = {
        k: sum(r["supplied"]["ownership"][k] for r in rows) for k in ("correct", "constant", "all_six")
    }
    totals["supplied"] = {
        k: sum(r["supplied"]["panels"][k]["correct"] for r in rows)
        for k, v in rows[0]["supplied"]["panels"].items()
        if isinstance(v, dict) and "correct" in v
    }
    return totals


def compare_reference(seed, row, cursor, coverage):
    old = cursor["runs"][f"{seed}_both"]
    repaired = coverage["runs"][f"{seed}_coverage"]
    replay = next(r for r in coverage["coverage_replay"] if r["seed"] == seed)
    preserved = {k: replay[k] == row[k] for k in SECTIONS}
    preserved.update(
        transfer=repaired["scores"] == row["transfer"],
        senses=repaired["senses"] == row["senses"],
        multi=old["multi"] == row["multi"],
    )
    preserved["order"] = all(
        row["order"][name][k] == value[k] for name, value in old["panels"].items() for k in ("raw", "worlds", "passed")
    )
    return preserved


def joint_results(out, seed, original, coverage):
    data = read(out / str(seed) / "joint.json")
    if data["seed"] != seed or set(data["runs"]) != set(READERS):
        raise ValueError("Invalid joint probe")
    summary = {}
    for arm, row in data["runs"].items():
        fp = original["runs"][f"{seed}_v419"]["fingerprint"] if arm in ("v419", "cursor") else coverage
        if row["fingerprint"] != fp:
            raise ValueError("Joint probe snapshot mismatch")
        summary[arm] = {}
        for form in FORMS:
            for depth in (1, 3):
                key = f"{form}/{depth}"
                panel = row["panels"][key]
                validate_order(panel, 2)
                summary[arm][key] = panel["worlds"]
    return summary


def combine(out, tok, *, experiment=False):
    original = read(Path("reports/bi_liquid_v419.json"))
    cursor = read(Path("reports/bi_liquid_v4110.json"))
    coverage = read(Path("reports/bi_liquid_v4111.json"))
    sizes = {name: len(groups[0]) for name, groups in ordered()}
    paired = read(out / "paired_language.json") if experiment else read(out / str(SEEDS[0]) / "v49.language.json")
    arms = ARMS if experiment else ("v49",)
    runs, checks, joint, public = {}, {}, {}, {}
    for seed in SEEDS:
        parent = coverage["runs"][f"{seed}_coverage"]["fingerprint"]
        if not experiment:
            public[seed] = verify(out / str(seed), tok, seed, parent)
            joint[seed] = joint_results(out, seed, original, parent)
        for arm in arms:
            runs[f"{seed}_{arm}"] = load_run(out, seed, arm, parent, paired, sizes)
        checks[seed] = compare_reference(seed, runs[f"{seed}_v49"], cursor, coverage)
    totals = {arm: aggregate([runs[f"{seed}_{arm}"] for seed in SEEDS]) for arm in arms}
    if not experiment:
        return dict(
            protocol="baca-v49-1",
            seeds=SEEDS,
            entries=ENTRIES,
            controls=checks,
            design=dict(worlds=WORLDS, assignments=sizes, fork=START, joint=JOINT_START, holdout=HOLDOUT),
            joint=joint,
            public=public,
            totals=totals,
            runs=runs,
        )
    difference = totals["nextlat"]["language"]["nll"] - totals["ntp"]["language"]["nll"]
    if not math.isclose(difference, paired["nextlat_minus_ntp"]["all_tokens"]["mean"], abs_tol=0.00001):
        raise ValueError("Paired evaluation does not match saved losses")
    return dict(
        protocol="baca-v49-nextlat-1",
        reference="bi_liquid_v49.json",
        seeds=SEEDS,
        entries=ENTRIES,
        controls=checks,
        design=dict(
            worlds=WORLDS,
            assignments=sizes,
            fork=START,
            steps=STEPS,
            batch=BATCH,
            width=WIDTH,
            holdout=HOLDOUT,
            lr=LR,
            weight=WEIGHT,
        ),
        language=paired,
        totals=totals,
        runs={k: v for k, v in runs.items() if not k.endswith("_v49")},
    )


def write(report, data):
    with report.open("x") as f:
        f.write("{\n")
        for key, value in data.items():
            if key != "runs":
                f.write(f'  "{key}": {json.dumps(value, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in data["runs"].items()))
        f.write("\n  }\n}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--experiment", action="store_true")
    args = p.parse_args()
    data = combine(args.out, load(args.tokenizer), experiment=args.experiment)
    print(data["controls"])
    for name, metrics in data["totals"].items():
        print(name, metrics["language"], metrics["memory"], metrics["facts"])
    write(args.report, data)
