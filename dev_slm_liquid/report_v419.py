"""Reconcile all development scores with portable inference bundles and the archived baseline."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from . import bundle_v418, bundle_v419
from .report_v414 import check_memory
from .report_v418 import check_depth
from .score_v413 import N
from .score_v419 import ARMS, COUNT, QUERIES, RECORDS, REVERSE_START, SECTIONS, START, forms
from .study_v412 import SEEDS
from .transfer_v418 import COUNT as LEXICAL_COUNT
from .transfer_v418 import PAIRS


def check_counts(scores, keys, limit):
    if set(scores) != set(keys) or any(type(v) is not int or not 0 <= v <= limit for v in scores.values()):
        raise ValueError("Invalid panel or denominator")


def check_tense(scores, reverse=False):
    if set(scores) != {f"{name}/{depth}" for name in QUERIES for depth in ("direct", "composed")}:
        raise ValueError("Missing relation family or depth")
    forms_set = set(forms(RECORDS))
    keys = forms_set if reverse else {f"{r}/{q}" for r, q in product(forms_set, repeat=2)}
    for record in scores.values():
        cells = record["cells"]
        check_counts(cells, keys, COUNT)
        low = max(0, sum(cells.values()) - (len(cells) - 1) * COUNT)
        if type(record["all"]) is not int or not low <= record["all"] <= min(cells.values()):
            raise ValueError("Inconsistent all-tense count")


def check(section, scores):
    if section in ("tense", "reverse"):
        check_tense(scores, section == "reverse")
    elif section == "facts":
        check_depth(scores)
    elif section == "lexical":
        check_counts(scores, (" ".join(pair) for pair in PAIRS), LEXICAL_COUNT)
    elif section == "memory":
        check_memory(scores["memory"])
        check_counts(scores["stress"], ("noise", "recover", "reverse_order", "reverse_twice", "repeat"), N)
        capacity = scores["capacity"].copy()
        if not 0 <= capacity.pop("full") <= 256:
            raise ValueError("Invalid full capacity count")
        check_counts(capacity, ("evicted", "new", "survivor", "all_sixteen"), 16)
    else:
        raise ValueError("Unknown evaluation")


def summarize(rows):
    total = {}
    for key in ("tense", "reverse"):
        if key not in rows[0]:
            continue
        total[key] = {
            panel: dict(
                correct=sum(sum(r[key][panel]["cells"].values()) for r in rows),
                all=sum(r[key][panel]["all"] for r in rows),
            )
            for panel in rows[0][key]
        }
    for key in ("lexical", "facts"):
        if key in rows[0]:
            counts = Counter()
            for r in rows:
                counts.update(r[key])
            total[key] = dict(counts)
    if "memory" in rows[0]:
        checks = Counter()
        for r in rows:
            m = r["memory"]
            checks.update(m["stress"])
            checks.update(
                revision=m["memory"]["revise_and_keep"],
                retention=m["memory"]["both"]["retention"],
                both_panels=m["memory"]["both_panels"],
                capacity=m["capacity"]["full"],
            )
        total["memory"] = dict(checks)
    return total


def combine(root, out):
    archive = json.loads(Path("reports/bi_liquid_v418.json").read_text())
    runs, totals, budget = {}, {}, {}
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            base = torch.load(root / str(seed) / "v418.pt", weights_only=True, map_location="cpu")
            if (
                base["seed"] != seed
                or base["backbone"] != archive["runs"][f"{seed}_v418"]["fingerprint"]
                or base["language"]["stats"]["fingerprint"] != archive["sources"]["stories"]["fingerprint"]
            ):
                raise ValueError("Unknown reference snapshot")
            model = bundle_v418.restore_bundle(base)
            entries = base["entries"]
            if arm != "v418":
                snapshot = "shuffled" if arm == "shuffled" else "v419"
                path = out / str(seed) / f"{snapshot}.pt"
                data = torch.load(path, weights_only=True, map_location="cpu")
                control = arm == "shuffled"
                source = archive["sources"]["shuffled" if control else "stories"]["fingerprint"]
                if data["baseline"]["fingerprint"] != _fingerprint(model) or data["source"] != source:
                    raise ValueError("Unmatched language or backbone")
                model = bundle_v419.load_bundle(path, control=control)
                entries = data["entries"]
            neural = sum(p.numel() for p in model.parameters())
            if neural != 2_009_665 or entries >= 2_500_000 or entries != budget.setdefault(arm, entries):
                raise ValueError("Wrong inference budget")
            fp = _fingerprint(model)
            row = dict(fingerprint=fp, backbone=base["backbone"])
            for section in ("tense", "lexical") if arm in ("shuffled", "unpooled") else SECTIONS:
                data = json.loads((out / f"{seed}_{arm}.{section}").read_text())
                if (data["section"], data["arm"], data["seed"], data["fingerprint"]) != (section, arm, seed, fp):
                    raise ValueError("Mismatched score")
                check(section, data["scores"])
                row[section] = data["scores"]
            if arm == "v418":
                ref = archive["runs"][f"{seed}_pooled_stories"]
                prior = archive["runs"][f"{seed}_v418"]
                if (
                    row["facts"] != ref["strict"]
                    or row["lexical"] != ref["lexical"]
                    or any(row["memory"][key] != prior[key] for key in ("memory", "stress", "capacity"))
                ):
                    raise ValueError("Baseline replay drift")
            runs[f"{seed}_{arm}"] = row
            rows.append(row)
        if len({r["backbone"] for r in rows}) != len(SEEDS):
            raise ValueError("Repeated seed")
        totals[arm] = summarize(rows)
    return dict(
        protocol="baca-v419-1",
        seeds=SEEDS,
        baseline="bi_liquid_v418.json",
        entries=budget,
        design=dict(
            start=START,
            reverse_start=REVERSE_START,
            worlds=COUNT,
            records=RECORDS,
            queries=QUERIES,
            assignments_per_cell=4,
            cells=16,
            reverse_cells=4,
            lexical_worlds=LEXICAL_COUNT,
        ),
        totals=totals,
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    data = combine(args.root, args.out)
    print(json.dumps(data["totals"]))
    with args.report.open("x", encoding="utf8") as f:
        f.write("{\n")
        for name, part in data.items():
            if name != "runs":
                f.write(f'  "{name}": {json.dumps(part, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in data["runs"].items()))
        f.write("\n  }\n}\n")
