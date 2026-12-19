"""Frozen paired development tests, with free generation and strict newline scoring."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v41 import BUDGET, DESIGNS, SEEDS, restore
from .readout_compare import competing_pair
from .supplied import example, load, target
from .supplied_eval import cases, generate


def paired(a, b):
    return dict(
        original=sum(a[1]),
        edited=sum(b[1]),
        both=sum(x and y for x, y in zip(a[1], b[1], strict=True)),
        changed=sum(x != y for x, y in zip(a[0], b[0], strict=True)),
    )


@torch.inference_mode()
def facts(model, tok, count=120):
    def predict(rows):
        pred = [v for j in range(0, len(rows), 24) for v in generate(model, tok, rows[j : j + 24])]
        return pred, [v == target(tok, e.answer)[0] for v, e in zip(pred, rows, strict=True)]

    def lookup(task, edit="base"):
        return predict([example(i, task, "development", edit) for i in range(count)])

    def guided(first, edit):
        # No gold bridge, no correction. Invalid first emissions count against the pair.
        rows, valid = [], []
        for i, v in enumerate(first[0]):
            e = example(i, "compose", "development", edit)
            if v is None or v < 16:
                continue
            noun = tok.decode([v]).strip()
            q = f"The {noun} is"
            if noun and tok.encode(" " + noun) == [v] and len(tok.encode(q)) == len(tok.encode("The key is")):
                valid.append(i)
                rows.append(replace(e, prompt=q))
        answers = [None] * count
        correct = [False] * count
        pred, hits = predict(rows)
        for i, v, hit in zip(valid, pred, hits, strict=True):
            answers[i], correct[i] = v, hit
        return answers, correct

    base, swap = lookup("compose"), lookup("compose", "binding")
    a, b = lookup("owner"), lookup("owner", "binding")
    comp = [competing_pair(i) for i in range(3 * count, 4 * count)]

    def fresh(edit):
        return predict([example(i, "compose", "development", edit) for i in range(5 * count, 6 * count)])

    unseen = fresh("base")
    return dict(
        worlds=count,
        owner=paired(a, b),
        color=paired(lookup("item"), lookup("item", "property")),
        composition=paired(base, swap),
        irrelevant=paired(base, lookup("compose", "irrelevant")),
        guided=paired(guided(a, "base"), guided(b, "binding")),
        competition=paired(*(predict(list(side)) for side in zip(*comp, strict=True))),
        fresh=paired(unseen, fresh("binding")),
        fresh_irrelevant=paired(unseen, fresh("irrelevant")),
        renamed_owner=sum(predict(cases("new_owner_lookup", count))[1]),
        missing_owner=sum(lookup("compose", "missing_owner")[1]),
        missing_item=sum(lookup("compose", "missing_item")[1]),
    )


def screen(tok, folder, task, seed, device, count):
    arms = tuple(DESIGNS) if task == "buttons" else ("v4", "v41")
    results = {}
    budget = None
    for arm in arms:
        model, stats = restore(folder / task / str(seed) / (arm + ".pt"), arm, seed, device)
        current = {k: stats[k] for k in BUDGET}
        if budget is not None and budget != current:
            raise ValueError("Mismatched budgets")
        budget = current
        if task == "facts":
            measures = facts(model, tok, count)
        else:
            from .probe_buttons_v41 import buttons

            measures = buttons(model, tok, count)
            if task == "joint":
                measures = dict(buttons=measures, facts=facts(model, tok, count))
        if _fingerprint(model) != stats["fingerprint"]:
            raise ValueError("Changed weights")
        results[arm] = dict(
            weights=stats["parameters"],
            fingerprint=stats["fingerprint"],
            final_window_nll=stats["curve"][-1]["mean_nll"],
            metrics=measures,
        )
        print(task, seed, arm, measures, flush=True)
    return dict(budget=budget, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("task", choices=("facts", "buttons", "joint"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--count", type=int, default=120)
    args = p.parse_args()
    if args.count <= 0:
        p.error("Use a positive world count")
    tok = load(args.tokenizer)
    for seed in args.seeds:
        result = screen(tok, args.folder, args.task, seed, args.device, args.count)
        with (args.folder / args.task / str(seed) / "scores.json").open("x", encoding="utf8") as f:
            json.dump(dict(device=args.device, **result), f, indent=2, allow_nan=False)
