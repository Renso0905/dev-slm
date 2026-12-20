"""Check matching backbones, control exposures and complete panels for v4.1.8."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import transfer_v418 as transfer
from .report_v414 import check_memory
from .report_v417 import check_scores
from .score_v413 import N
from .score_v415 import THREE_N
from .score_v418 import MODES, START
from .semantics import attach
from .study_v412 import SEEDS
from .study_v418 import ARMS, reader


def check_depth(scores):
    scores = scores.copy()
    for name in ("cycle", "branch"):
        if name not in scores or type(scores[name]) is not int or not 0 <= scores.pop(name) <= THREE_N:
            raise ValueError("Invalid extended reasoning panel")
    check_scores(scores, "v417")


def read(root, seed, arm, section, fingerprint):
    record = json.loads((root / f"{seed}_{arm}.{section}").read_text())
    if record["seed"] != seed or record.get("arm", record.get("mode")) != arm or record["fingerprint"] != fingerprint:
        raise ValueError("Mismatched screen")
    return record


def combine(root, v417, v415):
    reference = json.loads(Path("reports/bi_liquid_v417.json").read_text())
    totals = {mode: Counter() for mode in MODES}
    stress = {mode: Counter() for mode in ARMS}
    lexical = {mode: Counter() for mode in transfer.MODES}
    exposures, runs = {}, {}
    for seed in SEEDS:
        backbones = {arm: reader(v415 if arm == "specific" else v417, arm, seed) for arm in ARMS}
        for mode in MODES:
            model, stats = backbones[mode if mode in ARMS else "v418"]
            fp = stats["fingerprint"]
            result = read(root, seed, mode, "facts", fp)
            if result["parameters"] != stats["parameters"]:
                raise ValueError("Changed parameter budget")
            check_depth(result["strict"])
            totals[mode].update(result["strict"])
            if mode in ARMS:
                private = read(root, seed, mode, "memory", fp)
                check_memory(private["memory"])
                if not 0 <= private["capacity"]["full"] <= 256:
                    raise ValueError("Invalid capacity")
                added = private["stress"]
                if set(added) != {"noise", "recover", "reverse_order", "reverse_twice", "repeat"} or not all(
                    0 <= v <= N for v in added.values()
                ):
                    raise ValueError("Invalid revision stress scores")
                result.update({k: private[k] for k in ("memory", "capacity", "stress")})
                stress[mode].update(added)
            else:
                corpus = mode.removeprefix("pooled_")
                meta = attach(model, root, corpus)
                if result.pop("language") != meta:
                    raise ValueError("Mismatched story table")
                exposures[corpus] = meta
                result["language"] = corpus
            if mode in transfer.MODES:
                probe = read(root, seed, mode, "lexical", fp)
                if probe["language"] != exposures.get(result.get("language")):
                    raise ValueError("Changed transfer vectors")
                if set(probe["strict"]) != {" ".join(pair) for pair in transfer.PAIRS} or not all(
                    0 <= v <= transfer.COUNT for v in probe["strict"].values()
                ):
                    raise ValueError("Invalid tense probes")
                result["lexical"] = probe["strict"]
                lexical[mode].update(probe["strict"])
            runs[f"{seed}_{mode}"] = result

    for mode in ("specific", "v417"):
        if any(totals[mode][k] != v for k, v in reference["totals"][mode].items()):
            raise ValueError("Prior reasoning replay drifted")
    for key, value in exposures["stories"].items():
        if key not in ("mode", "fingerprint") and exposures["shuffled"][key] != value:
            raise ValueError("Unmatched language control")
    if exposures["stories"]["fingerprint"] == exposures["shuffled"]["fingerprint"]:
        raise ValueError("Missing language control")
    return dict(
        protocol="baca-v418-1",
        seeds=SEEDS,
        schedule=reference["schedule"],
        stream=reference["stream"],
        sources=exposures,
        four_edits=reference["four_edits"],
        eight_edits=reference["eight_edits"],
        extra=dict(
            branch_cycle_start=START, stress_start=18000, lexical_start=transfer.START, lexical_n=transfer.COUNT
        ),
        strict=totals,
        stress=stress,
        lexical=lexical,
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "v417", "v415", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    data = combine(args.root, args.v417, args.v415)
    with args.output.open("x", encoding="utf8") as f:
        f.write("{\n")
        for key, value in data.items():
            if key != "runs":
                f.write(f'  "{key}": {json.dumps(value, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in data["runs"].items()))
        f.write("\n  }\n}\n")
