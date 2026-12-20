"""Validate the complete v4.1.7 comparison before publishing its scorecard."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .context_v417 import sentences
from .report_v414 import check_memory
from .score_v413 import START, N, check_holdouts
from .score_v415 import CONFIRM_START, RENAMED_VERBS, THREE_N
from .score_v416 import DEPTHS, TESTS
from .score_v417 import ARMS, BASELINE, PROBES, REFERENCE, validate
from .study_v412 import SEEDS, restore
from .supplied import load


def check_scores(scores, arm):
    subset = ("direct", "composed", "renamed_composed", "reworded")
    required = PROBES if arm not in ("legacy", "ungated") else subset
    if set(scores) != {*required, *DEPTHS, "joint"}:
        raise ValueError("Missing or unexpected test panel")
    for key, value in scores.items():
        if type(value) is not int or not 0 <= value <= (N if key in required else THREE_N):
            raise ValueError("Invalid strict count")
    depths = [scores[k] for k in DEPTHS]
    if not max(0, sum(depths) - 2 * THREE_N) <= scores["joint"] <= min(depths):
        raise ValueError("Inconsistent joint depth score")


def exposure_budget(tok):
    bags = [Counter(i for line in sentences(mode) for i in tok.encode(line)) for mode in (False, True)]
    if bags[0] != bags[1]:
        raise ValueError("Language exposures differ in token counts")
    return bags[0].total()


def combine(root, tok, reference):
    tokens = exposure_budget(tok)
    runs = {}
    totals = {k: reference["totals"][k] for k in BASELINE}
    for seed in SEEDS:
        model, stats = restore(root / str(seed) / "v417.pt")
        validate(stats, seed, reference)
        for arm in ARMS:
            key = f"{seed}_{arm}"
            suffix = ".exact" if arm in ("context", "scrambled") else ""
            record = json.loads((root / f"{key}{suffix}.json").read_text())
            fingerprint = stats["fingerprint"]
            if arm == "retrofit":
                fingerprint = reference["runs"][f"{seed}_v416a"]["fingerprint"]
            if (
                (record["seed"], record["arm"]) != (seed, arm)
                or record["fingerprint"] != fingerprint
                or record["parameters"] != model.counts()["inference_total"]
            ):
                raise ValueError("Wrong evaluation weights")
            check_scores(record["strict"], arm)
            if arm == "v417":
                check_memory(record["memory"])
                if not 0 <= record["selected_person"] <= THREE_N or not 0 <= record["capacity"]["full"] <= 256:
                    raise ValueError("Invalid diagnostic")
            if arm in ("context", "scrambled"):
                from .context_v417 import attach

                expected = attach(model, tok, arm)
                if record["exposure"] != expected or expected["tokens"] != tokens:
                    raise ValueError("Unexpected exposure")
            runs[key] = record
            target = totals.setdefault(arm, {})
            for name, count in record["strict"].items():
                target[name] = target.get(name, 0) + count
    if len({r["fingerprint"] for r in runs.values()}) != 2 * len(SEEDS):
        raise ValueError("Missing an independent seed")
    if reference["four_edits"] != dict(start=START, worlds=N) or reference["eight_edits"] != dict(
        start=CONFIRM_START, worlds=THREE_N
    ):
        raise ValueError("Changed development indices")
    if any(set(totals[a]) != {*TESTS, *DEPTHS, "joint"} for a in BASELINE):
        raise ValueError("Incomplete baseline results")
    return dict(
        protocol="baca-v417-1",
        reference=str(REFERENCE.as_posix()),
        seeds=SEEDS,
        schedule=reference["schedule"],
        stream=reference["stream"],
        primary_held_out_tokens=check_holdouts(tok, extra_words=RENAMED_VERBS.values()),
        four_edits=reference["four_edits"],
        eight_edits=reference["eight_edits"],
        device="cpu",
        totals=totals,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = combine(args.root, load(args.tokenizer), json.loads(REFERENCE.read_text()))
    with args.output.open("x", encoding="utf8") as f:
        f.write("{\n")
        for key, value in report.items():
            if key != "runs":
                f.write(f'  "{key}": {json.dumps(value, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in report["runs"].items()))
        f.write("\n  }\n}\n")
