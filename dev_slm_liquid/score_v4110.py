"""Paired first-token, termination and strict evidence probes on frozen exports."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .progress_v4110 import ARMS
from .readout_trace import prepare
from .replay_v4110 import load_reference
from .score_v418 import cycle
from .study_v412 import SEEDS
from .supplied import LOOPS, PEOPLE, Example, load, target
from .supplied_eval import choose

WORLDS = 40
STARTS = dict(repeat=24000, depth=24100, middle=24200, first=28200, late=28300, pieces=28400, multi=28500)
METRICS = ("reached", "selected", "first", "newline", "strict")


def repeated(index, depth):
    """Keep the eight permutations and walk the public records for scoring only."""
    for row in cycle(index):
        records = tuple(s.replace(" met ", " saw ").replace(" called ", " saw ") for s in row.records)
        links = {s.split()[1]: s.split()[-1][:-1] for s in records}
        subject = row.prompt.split()[-4]
        answer = subject
        for _ in range(depth):
            answer = links[answer]
        prompt = "The " + "person the " * depth + subject + " saw" * depth
        yield replace(row, records=records, prompt=prompt, answer=answer)


def branches(index, kind):
    """Same facts and bag of predicates. The order alone changes the endpoint."""
    rng = Random(index)
    a, b, c, d, e, f = rng.sample(PEOPLE, 6)
    if kind == "first":
        x, y = "helped", "followed"
        edges = [(a, x, b), (a, y, c), (b, y, d), (c, x, e), (d, x, f), (e, x, a)]
        probes = [((x, y, x), f), ((y, x, x), a)]
    elif kind in ("late", "pieces"):
        x, y = ("helped", "followed") if kind == "late" else ("admired", "spotted")
        edges = [(a, x, b), (b, y, c), (c, x, d), (c, y, e), (d, y, a), (e, x, b)]
        probes = [((x, y, x, y), a), ((x, y, y, x), b)]
    elif kind == "middle":
        x, y = "saw", "met"
        edges = [(a, x, b), (b, x, c), (b, y, d), (c, y, e), (d, x, f), (e, y, a)]
        probes = [((x, x, y), e), ((x, y, x), f)]
    else:
        raise ValueError("Unknown branch panel")
    rng.shuffle(edges)
    records = tuple(f"The {s} {v} the {t}." for s, v, t in edges)
    noun = "person" if kind == "middle" else "one"
    for words, answer in probes:
        prompt = "The " + f"{noun} the " * len(words) + a + " " + " ".join(words)
        yield Example(Scope(f"order/{kind}/{index}", "development"), records, prompt, answer)


def panels():
    for name, start in STARTS.items():
        indices = range(start, start + WORLDS)
        if name == "multi":
            continue
        if name in ("depth", "repeat"):
            for d in range(1, 5) if name == "depth" else (3,):
                yield f"{name}{d}", [list(repeated(i, d)) for i in indices]
        else:
            yield name, [list(branches(i, name)) for i in indices]


@torch.inference_mode()
def trace(model, tok, examples):
    """Same two-action budget as supplied_eval.generate. Record the separate decisions."""
    if model.training or any(row.scope.split != "development" for row in examples):
        raise ValueError("Expected frozen development reader")
    x, rows, allow, mem = prepare(model, tok, examples)
    stop = tok.token_to_id("\n")
    observed = []

    def capture(module, args, result):
        paths = torch.cat((args[0][:, -1, :, 32:], result[:, -1:]), dim=1)
        keys = mem.sources.ids.gather(1, paths.argmax(-1))
        observed.append(keys.masked_fill(paths.amax(-1) <= 0, -1))

    options = dict(encoded_mem=mem, num_loops=LOOPS, pointer_features=True)
    with model.cell.binding.selector.register_forward_hook(capture):
        h, cache, _ = model.forward_hidden(x, rows=rows, attention_allow_mask=allow, use_cache=True, **options)
    first = choose(model, h, mem, stop, 2)
    emitted = x.new_tensor([[action[0]] for action in first])
    h, _, _ = model.forward_hidden(emitted, past_cache=cache, **options)
    last = choose(model, h, mem, stop, 1)
    (pointers,) = observed
    gold = x.new_tensor([target(tok, row.answer)[0] for row in examples])
    correct = pointers == gold[:, None]
    word = emitted[:, 0] == gold
    newline = torch.tensor([a == [stop] and len(b) == 1 for a, b in zip(last, first, strict=True)], device=x.device)
    return torch.stack((correct[:, :-1].any(1), correct[:, -1], word, newline, word & newline), dim=1).cpu()


def score(model, tok, groups):
    cases = [row for group in groups for row in group]
    start = perf_counter()
    hits = torch.cat([trace(model, tok, cases[i : i + 40]) for i in range(0, len(cases), 40)])
    elapsed = perf_counter() - start
    strict = hits.reshape(len(groups), len(groups[0]), len(METRICS)).all(1)
    return dict(
        answers=len(cases),
        raw=dict(zip(METRICS, hits.sum(0).tolist(), strict=True)),
        worlds=dict(zip(METRICS, strict.sum(0).tolist(), strict=True)),
        passed=[i for i, ok in enumerate(strict[:, -1]) if ok],
        seconds=round(elapsed, 3),
    )


@torch.inference_mode()
def multiword(model, tok):
    """Free greedy decoding, including span actions, to a fixed three-token limit."""
    stop = tok.token_to_id("\n")
    totals = dict(first=0, early_stop=0, strict=0)
    for i in range(STARTS["multi"], STARTS["multi"] + 12):
        rng = Random(i)
        people = rng.sample(PEOPLE, 6)
        colors = rng.sample(("red", "blue", "green", "black", "white", "gold"), 6)
        facts = [f"The {p} saw the {c} car." for p, c in zip(people, colors, strict=True)]
        rng.shuffle(facts)
        row = Example(Scope(f"span/{i}", "development"), tuple(facts), f"The {people[0]} saw the", colors[0] + " car")
        x, rows, allow, mem = prepare(model, tok, [row])
        opts = dict(encoded_mem=mem, num_loops=LOOPS, pointer_features=True, use_cache=True)
        h, cache, _ = model.forward_hidden(x, rows=rows, attention_allow_mask=allow, **opts)
        out = []
        while len(out) < 3:
            (action,) = choose(model, h, mem, stop, 3 - len(out))
            out.extend(action)
            if stop in action or len(out) == 3:
                break
            h, cache, _ = model.forward_hidden(x.new_tensor([action]), past_cache=cache, **opts)
        expected = tok.encode(" " + row.answer + "\n")
        if len(expected) != 3:
            raise ValueError("Expected two answer tokens and newline")
        totals["first"] += int(out[0] == expected[0])
        totals["early_stop"] += int(stop in out[:2])
        totals["strict"] += int(out == expected)
    return totals


def run(root, tok, out, seed, arm):
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"{seed}.{arm}.json"
    if path.exists():
        raise FileExistsError(path)
    model, row = load_reference(root, tok, seed, arm)
    results = {}
    for name, groups in panels():
        results[name] = score(model, tok, groups)
        print(seed, arm, name, results[name]["worlds"], flush=True)
    multi = multiword(model, tok)
    if _fingerprint(model) != row["fingerprint"]:
        raise ValueError("Changed inference state")
    with path.open("x") as f:
        json.dump(dict(seed=seed, arm=arm, fingerprint=row["fingerprint"], panels=results, multi=multi), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    args = p.parse_args()
    tokenizer = load(args.tokenizer)
    for mode in args.arms:
        run(args.root, tokenizer, args.out, args.seed, mode)
