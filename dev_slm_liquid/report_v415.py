"""Audit and combine Bi-Liquid BACA v4.1.5 matched records and ablations."""

import argparse
import json
from pathlib import Path

from .report_v414 import check_memory
from .score_v413 import N, check_holdouts
from .score_v415 import ARMS, CONFIRM_START, RENAMED_VERBS, THREE_N, THREE_START, validate
from .study_v412 import SEEDS
from .supplied import load


def check_columns(score, n, width):
    columns = score["columns"]
    if (
        len(columns) != width
        or max(columns) > n
        or sum(columns) != score["single"]
        or not (max(0, sum(columns) - (width - 1) * n) <= score["strict"] <= min(columns))
    ):
        raise ValueError("Invalid counterfactual score")


def collect(root, archive, arm, seed):
    key = f"{seed}_{arm}"
    screens = ["paths", "transfer", "cross"]
    if arm != "v414":
        screens.extend(("memory", "capacity", "devices", "facts", "controls", "specific", "confirm"))
    rows = {}
    stats = None
    for name in screens:
        data = json.loads((root / f"{key}.{name}").read_text())
        validate(data["stats"], arm, seed, archive)
        if stats is not None and stats != data["stats"]:
            raise ValueError("Inconsistent weights across evaluations")
        stats = data["stats"]
        expected = "cpu" if name in ("memory", "capacity", "cross", "specific", "confirm") else "cuda"
        if data["screen"] != name or data["device"] != expected:
            raise ValueError("Unexpected evaluation device or screen")
        rows[name] = data["result"]
    if arm == "v414":
        prior = archive["runs"][key]
        rows.update({k: prior[k] for k in ("memory", "capacity", "devices", "facts")})
    check_memory(rows["memory"])
    for condition, name in (("records", "competition"), ("query", "query")):
        if rows["paths"]["native"][condition]["correct"] != rows["facts"]["pairs"][name]:
            raise ValueError("Free answers and traces disagree")
    for name, width in (("renamed_direct", 4), ("renamed_composed", 2), ("three", 8)):
        check_columns(rows["transfer"][name], THREE_N if name == "three" else N, width)
    for screen in ("cross", "specific") if arm != "v414" else ("cross",):
        for name in ("both", "synonym", "novel", "stop_1", "stop_2"):
            shape = (THREE_N, 8) if name.startswith("stop_") else (N, 4)
            check_columns(rows[screen][name], *shape)
    if arm != "v414":
        check_columns(rows["specific"]["three"], THREE_N, 8)
        for mode in ("native", "specific"):
            check_columns(rows["confirm"][mode], THREE_N, 24)
        if set(rows["controls"]) != {"flat", "stop", "off", "reset"}:
            raise ValueError("Missing frozen controls")
    return dict(fingerprint=stats["fingerprint"], parameters=stats["parameters"], final_nll=stats["final_nll"], **rows)


def combine(root, archive):
    runs = {f"{seed}_{arm}": collect(root, archive, arm, seed) for seed in SEEDS for arm in ARMS}
    if len({r["fingerprint"] for r in runs.values()}) != len(runs):
        raise ValueError("Unexpected duplicate weights")
    return dict(
        protocol="baca-v415-1",
        schedule=archive["schedule"],
        stream=archive["runs"][f"{SEEDS[0]}_v414"]["stream"],
        trials_per_seed=dict(
            archive["trials_per_seed"], three_start=THREE_START, three_worlds=THREE_N, confirm_start=CONFIRM_START
        ),
        archived_reference_screens=["memory", "capacity", "devices", "facts"],
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = json.loads(Path("reports/bi_liquid_v414.json").read_text())
    report = combine(args.root, archive)
    report["held_out_token_count"] = check_holdouts(load(args.tokenizer), extra_words=RENAMED_VERBS.values())
    with args.output.open("x", encoding="utf8") as f:
        f.write("{\n")
        for key, value in report.items():
            if key != "runs":
                f.write(f'  "{key}": {json.dumps(value)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in report["runs"].items()))
        f.write("\n  }\n}\n")
