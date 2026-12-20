"""Score exported v4.9 readers on the entire BACA development suite."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .bundle_v49 import ARMS, SEEDS, count, load_bundle
from .report_v419 import check
from .report_v4111 import sense_score, validate
from .score_v419 import SECTIONS, evaluate
from .score_v4110 import WORLDS, multiword, panels, score
from .score_v4111 import evaluate as transfer
from .supplied import PEOPLE, Example, load
from .supplied_eval import score as supplied_score
from .supplied_replication import balanced

START = 31000
EXTRA = ("order", "transfer", "senses", "multi", "supplied")
SUITE = (*SECTIONS, *EXTRA)


def fork(index):
    """Fresh fork and return. Both prompts contain the same links in different orders."""
    rng = Random(index)
    a, b, c, d, e, f = rng.sample(PEOPLE, 6)
    x, y = "called", "helped"
    edges = [(a, x, b), (b, x, c), (b, y, d), (c, y, a), (d, x, e), (e, y, f)]
    rng.shuffle(edges)
    records = tuple(f"The {s} {v} the {t}." for s, v, t in edges)
    for verbs, answer in (((x, x, y), a), ((x, y, x), e)):
        prompt = f"The one the one the one the {a} " + " ".join(verbs)
        yield Example(Scope(f"fork/development/{index}", "development"), records, prompt, answer)


def ordered():
    yield from panels()
    yield "fork", [list(fork(i)) for i in range(START, START + WORLDS)]


@torch.inference_mode()
def section(model, tok, name):
    if name == "supplied":
        return dict(panels=supplied_score(model, tok, 120), ownership=balanced(model, tok, 120))
    if name == "order":
        return {k: score(model, tok, groups) for k, groups in ordered()}
    if name == "transfer":
        scores = transfer(model, tok)
        validate(scores)
        return scores
    if name == "senses":
        return sense_score(model, tok)
    if name == "multi":
        return multiword(model, tok)
    scores = evaluate(model, tok, name)
    check(name, scores)
    return scores


def run(out, tok, seed, arm, sections):
    ref = json.loads(Path("reports/bi_liquid_v4111.json").read_text())
    parent = ref["runs"][f"{seed}_coverage"]["fingerprint"]
    folder = out / str(seed)
    model = load_bundle(folder / f"{arm}.pt", arm=arm, parent=parent)
    if model.seed != seed:
        raise ValueError("Unexpected seed")
    before = _fingerprint(model)
    for name in sections:
        dest = folder / f"{arm}.{name}.json"
        if dest.exists():
            raise FileExistsError(dest)
        start = perf_counter()
        scores = section(model, tok, name)
        if _fingerprint(model) != before:
            raise ValueError("Evaluation changed exported state")
        data = dict(
            seed=seed,
            arm=arm,
            fingerprint=before,
            section=name,
            scores=scores,
            entries=count(model),
            seconds=round(perf_counter() - start, 3),
        )
        with dest.open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(seed, arm, name, data["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["v49"])
    parser.add_argument("--sections", nargs="+", choices=SUITE, default=SUITE)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    for arm in args.arms:
        run(args.out, tok, args.seed, arm, args.sections)
