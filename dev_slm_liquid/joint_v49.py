"""Cross first-hop vocabulary and repeated hops in the same development query."""

import argparse
import json
from pathlib import Path
from random import Random

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .bundle_v49 import SEEDS, load_bundle
from .progress_v4110 import Cursor
from .score_v4110 import WORLDS, score
from .study_v4111 import reader
from .supplied import PEOPLE, Example, load

START = 32000
READERS = ("v419", "cursor", "coverage", "v49")
FORMS = ("sees", "observes")


def crossed(index, form, depth):
    """Switch which branch starts with sees. Only one assignment returns to the source."""
    if form not in FORMS or depth not in (1, 3):
        raise ValueError("Unexpected joint probe")
    rng = Random(index)
    a, b, c, d, e, f = rng.sample(PEOPLE, 6)
    order = rng.sample(range(6), 6)
    for swap in (0, 1):
        left, right = (b, c) if not swap else (c, b)
        edges = [
            (a, "sees", left),
            (a, "has", right),
            (b, "called", d),
            (d, "called", e),
            (c, "called", f),
            (f, "called", a),
        ]
        facts = [f"The {src} {verb} the {end}." for src, verb, end in edges]
        prompt = "The " + "person the " * depth + a + " " + form + " called" * (depth - 1)
        answer = left if depth == 1 else (a if swap else e)
        yield Example(
            Scope(f"joint/development/{index}", "development"), tuple(facts[j] for j in order), prompt, answer
        )


def run(root, out, tok, seed):
    result = {}
    for name in READERS:
        if name == "v49":
            model = load_bundle(out / str(seed) / "v49.pt")
        else:
            model, _ = reader(root, tok, seed, "coverage" if name == "coverage" else "v419")
            if name == "cursor":
                model.cursor = Cursor("both", tok.reg_ids)
        if model.seed != seed:
            raise ValueError("Wrong seed")
        before = _fingerprint(model)
        panels = {}
        for form in FORMS:
            for depth in (1, 3):
                cases = [list(crossed(i, form, depth)) for i in range(START, START + WORLDS)]
                panels[f"{form}/{depth}"] = score(model, tok, cases)
        if _fingerprint(model) != before:
            raise ValueError("Changed model")
        result[name] = dict(fingerprint=before, panels=panels)
        print(seed, name, [r["worlds"]["strict"] for r in panels.values()], flush=True)
    with (out / str(seed) / "joint.json").open("x") as f:
        json.dump(dict(seed=seed, runs=result), f, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    for seed in SEEDS:
        run(args.root, args.out, tok, seed)
