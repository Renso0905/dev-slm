"""Check paired training, coverage replay and a post-fit subject intervention."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .report_v419 import check, summarize
from .score_v419 import COUNT, SECTIONS
from .score_v4111 import PAIRS, START
from .study_v4111 import ARMS, SEEDS, STEPS, reader
from .supplied import Example, load, target
from .supplied_eval import generate

SENSE_START = 29200


def senses(index, swap, subject):
    """Artificial contrast: identical relation cues, only the subject changes."""
    rng = Random(index)
    items = rng.sample(["key", "ball", "car", "book", "map"], 2)
    people = ("teacher", "box")
    facts = [
        f"The {who} {verb} the {items[j ^ swap]}." for who in people for j, verb in enumerate(("grasped", "contained"))
    ]
    facts += [f"The {item} is {color}." for item, color in zip(items, ("red", "blue"), strict=True)]
    rng.shuffle(facts)
    return Example(
        Scope(f"sense/{index}", "development"), tuple(facts), f"The {people[subject]} held the", items[subject ^ swap]
    )


@torch.inference_mode()
def sense_score(model, tok):
    hits = []
    for swap, subject in product((0, 1), repeat=2):
        rows = [senses(i, swap, subject) for i in range(SENSE_START, SENSE_START + COUNT)]
        results = generate(model, tok, rows)
        hits.append([p == target(tok, row.answer)[0] for p, row in zip(results, rows, strict=True)])
    h = torch.tensor(hits)
    return dict(strict=int(h.all(0).sum()), teacher_box=h.view(2, 2, COUNT).sum((0, 2)).tolist())


def validate(scores):
    keys = {f"{f}/{d}/{p}" for f, d, p in product(("direct", "thing"), ("forward", "reverse"), PAIRS)}
    if set(scores) != keys | {"literal", "unrelated", "absent"}:
        raise ValueError("Incorrect panel keys")
    for name, result in scores.items():
        correct = result["strict"]
        if type(correct) is not int or not 0 <= correct <= COUNT:
            raise ValueError("Invalid strict count")
        if name in keys:
            x, y = result["individual"]
            if not all(type(k) is int and correct * 2 <= k <= COUNT * 2 for k in (x, y)):
                raise ValueError("Impossible verb count")
            total = x + y
        else:
            total = result["responses"]
        if type(total) is not int or not correct * 4 <= total <= 3 * COUNT + correct:
            raise ValueError("Invalid response count")


def combine(root, out, tok):
    archive = json.loads(Path("reports/bi_liquid_v419.json").read_text())
    stream = None
    runs, replay = {}, []
    for seed in SEEDS:
        data = json.loads((out / f"{seed}.json").read_text())
        original = archive["runs"][f"{seed}_v419"]
        repeat = json.loads((out / f"{seed}.replay").read_text())
        if data["seed"] != seed or repeat["seed"] != seed or (stream and data["stream"] != stream):
            raise ValueError("Mismatched stream or seed")
        stream = data["stream"]
        for section in SECTIONS:
            check(section, repeat[section])
        if any(original[k] != repeat[k] for k in ("memory", "facts")):
            raise ValueError("Preservation failure")
        replay.append(repeat)
        for arm in ARMS:
            result = data["runs"][arm]
            validate(result["scores"])
            weights = None
            if arm in ("verb", "context"):
                saved = torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True)
                if (saved["seed"], saved["arm"], saved["stream"], saved["training"]) != (
                    seed,
                    arm,
                    stream,
                    result["training"],
                ):
                    raise ValueError("Mismatched training")
                training = result["training"]
                if training["initial"] != data["runs"]["verb"]["training"]["initial"] or training["updates"] != STEPS:
                    raise ValueError("Mismatched start or schedule")
                weights = saved["weights"]
            model, entries = reader(root, tok, seed, arm, weights)
            if weights is not None and _fingerprint(model.cell.binding.walk.predicates.scorer) != training["final"]:
                raise ValueError("Wrong scorer fingerprint")
            if (entries, _fingerprint(model)) != (result["entries"], result["fingerprint"]):
                raise ValueError("Wrong model")
            if arm == "coverage" and (entries, result["fingerprint"]) != (repeat["entries"], repeat["fingerprint"]):
                raise ValueError("Wrong replay")
            result["senses"] = sense_score(model, tok)
            runs[f"{seed}_{arm}"] = result
    totals = {}
    for arm in ARMS:
        rows = [runs[f"{seed}_{arm}"] for seed in SEEDS]
        counters = {key: sum(r["scores"][key]["strict"] for r in rows) for key in rows[0]["scores"]}
        totals[arm] = dict(
            strict=sum(v for k, v in counters.items() if "/" in k),
            cells=counters,
            senses=sum(r["senses"]["strict"] for r in rows),
            teacher_box=[sum(r["senses"]["teacher_box"][j] for r in rows) for j in range(2)],
        )
    return dict(
        protocol="baca-v4111-1",
        reference="bi_liquid_v419.json",
        seeds=SEEDS,
        stream=stream,
        worlds=COUNT,
        start=START,
        sense_start=SENSE_START,
        pairs=PAIRS,
        totals=totals,
        coverage=summarize(replay),
        coverage_replay=replay,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out", "report"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = combine(args.root, args.out, load(args.tokenizer))
    print(data["totals"], data["coverage"])
    with args.report.open("x") as f:
        f.write("{\n")
        for k, part in data.items():
            if k != "runs":
                f.write(f'  "{k}": {json.dumps(part, allow_nan=False)},\n')
        f.write('  "runs": {\n')
        f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in data["runs"].items()))
        f.write("\n  }\n}\n")
