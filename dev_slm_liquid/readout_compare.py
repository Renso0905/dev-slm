"""Evaluate the same v4 weights with and without the optional copy-path prior."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v4 import restore
from .copy_path import CopyPath
from .supplied import example, inputs, load, target
from .supplied_eval import cases, generate

FULL = (
    "base",
    "binding",
    "property",
    "question",
    "irrelevant",
    "reorder",
    "owner",
    "item",
    "new_items",
    "new_owner_lookup",
    "new_color_lookup",
    "missing_owner",
    "missing_item",
    "paraphrase",
)


def evaluate(model, tok, path, start, count, kinds=FULL):
    predictions, correct = {}, {}
    for kind in kinds:
        rows = cases(kind, start + count)[start:]
        pred = [v for i in range(0, count, 24) for v in generate(model, tok, rows[i : i + 24], copy_path=path)]
        predictions[kind] = pred
        correct[kind] = [v == target(tok, e.answer)[0] for v, e in zip(pred, rows, strict=True)]
    pairs = {}
    for kind in ("binding", "property", "question", "irrelevant", "reorder", "paraphrase"):
        if kind in predictions:
            pairs[kind] = dict(
                changed=sum(a != b for a, b in zip(predictions["base"], predictions[kind], strict=True)),
                both_correct=sum(a and b for a, b in zip(correct["base"], correct[kind], strict=True)),
            )
    return dict(correct={k: sum(v) for k, v in correct.items()}, paired=pairs)


@torch.inference_mode()
def compare(model, tok, count=120):
    if count < 1 or model.training:
        raise ValueError("Expected nonempty frozen comparison")
    before = _fingerprint(model)
    report = dict(
        fingerprint=before,
        parameters=sum(p.numel() for p in model.parameters()),
        worlds_per_split=count,
        device=str(model.embedder.logit_gain.device),
    )
    for split, start in (("original", 0), ("additional", count)):
        report[split] = {}
        for name, path in (("baseline", None), ("copy_path", CopyPath())):
            report[split][name] = evaluate(model, tok, path, start, count)
            print(split, name, report[split][name], flush=True)
    for name, path in (
        ("suffix_only", CopyPath(direct=False, join=False)),
        ("no_join", CopyPath(join=False)),
        ("no_suffix", CopyPath(suffix=False)),
    ):
        report["additional"][name] = evaluate(model, tok, path, count, count, ("base", "binding"))
        print(name, report["additional"][name], flush=True)
    if before != _fingerprint(model):
        raise RuntimeError("Weights changed")
    return report


@torch.inference_mode()
def stress(model, tok, count=120, *, confirm=False):
    """Test how much the fixed prior alone reveals and remove the familiar final prompt cue."""
    if model.training or count < 1:
        raise ValueError("Expected nonempty frozen comparison")
    before = _fingerprint(model)
    device = model.embedder.logit_gain.device
    start = 2 * count if confirm else count
    report = dict(fingerprint=before, worlds=count, start=start, device=str(device))
    policies = {"baseline": None, "copy_path": CopyPath()}
    prompts = ["original_prompt", "different_ending"]
    if confirm:
        policies["endpoint"] = CopyPath(endpoint=True)
        prompts.append("question_mark")
    for name in prompts:
        paired = {}
        for edit in ("base", "binding"):
            rows = cases(edit, start + count)[start:]
            if name != "original_prompt":
                mark = "?" if name == "question_mark" else ""
                rows = [replace(e, prompt=f"Which color belongs to the {e.prompt.split()[-2]}{mark}") for e in rows]
            outcomes = {key: [] for key in policies}
            outcomes["unique_prior_max"] = []
            for i in range(0, count, 24):
                batch = rows[i : i + 24]
                x, pool, events = inputs(tok, batch, device)
                # The fixed bias uses only record boundaries, IDs and exact identity links.
                # Count tied positions as failures. This control never decodes or scores the newline.
                mem = model.encode_episodic_memory(pool)
                src = CopyPath(endpoint=confirm).bind(mem, x[:, : events[0].prefix]).sources
                bias = src.bias.masked_fill(~src.valid, -torch.inf)
                top = bias == bias.amax(-1, keepdim=True)
                unique = src.ids.gather(1, bias.argmax(-1, keepdim=True))[:, 0].masked_fill(top.sum(-1) != 1, -1)
                outcomes["unique_prior_max"].extend(unique.tolist())
                for key, policy in policies.items():
                    outcomes[key].extend(generate(model, tok, batch, copy_path=policy))
            gold = [target(tok, e.answer)[0] for e in rows]
            paired[edit] = {k: [a == b for a, b in zip(pred, gold, strict=True)] for k, pred in outcomes.items()}
        report[name] = {
            k: dict(correct=sum(v), both_correct=sum(a and b for a, b in zip(v, paired["binding"][k], strict=True)))
            for k, v in paired["base"].items()
        }
    if before != _fingerprint(model):
        raise RuntimeError("Weights changed")
    return report


def competing_pair(index):
    """Hold every person/item co-occurrence fixed and switch only the verbs."""
    first = example(index, "compose", "development")
    other = example(index, "compose", "development", "question")
    a, b = (e.prompt.split()[-2] for e in (first, other))
    items = {r.split()[1]: r.split()[-1][:-1] for r in first.records if " has " in r}
    order = Random(index).sample(range(6), 6)

    def world(verbs, answer):
        records = [f"The {p} {verbs[int(p != q)]} the {items[q]}." for p in (a, b) for q in (a, b)]
        records += [f"The {items[a]} is {first.answer}.", f"The {items[b]} is {other.answer}."]
        return replace(
            first,
            records=tuple(records[i] for i in order),
            prompt=f"The color of the item the {a} has is",
            answer=answer,
        )

    return world(("has", "saw"), first.answer), world(("saw", "has"), other.answer)


@torch.inference_mode()
def competition(model, tok, count=120):
    before = _fingerprint(model)
    pairs = [competing_pair(i) for i in range(3 * count, 4 * count)]
    report = dict(fingerprint=before, worlds=count, start=3 * count, device=str(model.embedder.logit_gain.device))
    for name, policy in (("baseline", None), ("endpoint", CopyPath(endpoint=True))):
        predictions, correct = [], []
        for side in range(2):
            rows = [pair[side] for pair in pairs]
            pred = [v for i in range(0, count, 24) for v in generate(model, tok, rows[i : i + 24], copy_path=policy)]
            predictions.append(pred)
            correct.append([v == target(tok, e.answer)[0] for v, e in zip(pred, rows, strict=True)])
        report[name] = dict(
            correct=sum(correct[0]),
            changed=sum(a != b for a, b in zip(*predictions, strict=True)),
            both_correct=sum(a and b for a, b in zip(*correct, strict=True)),
        )
    if _fingerprint(model) != before:
        raise RuntimeError("Weights changed")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--stress", action="store_true")
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--competition", action="store_true")
    args = p.parse_args()
    model, _ = restore(args.folder, "V4", args.device)
    tokenizer = load(args.tokenizer)
    if args.competition:
        report = competition(model, tokenizer)
    elif args.stress or args.confirm:
        report = stress(model, tokenizer, confirm=args.confirm)
    else:
        report = compare(model, tokenizer)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
