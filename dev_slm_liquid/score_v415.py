"""Matched v4.1.5 development comparison and frozen walk interventions for #60."""

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope

from .progression import progression
from .readout_compare import competing_pair
from .score_v413 import START, N, score_columns, variant
from .score_v414 import SCREENS, evaluate_model
from .study_v412 import SEEDS, WALK_ARMS, fresh, restore
from .supplied import COLORS, ITEMS, PEOPLE, Example, load
from .verify_paths import direct_pairs

ARMS = ("v414", *WALK_ARMS)
RENAMED_VERBS = {"has": "found", "saw": "took"}
THREE_START = 12300
CONFIRM_START = 15500
THREE_N = 40


def rename_verbs(row):
    if row.scope.split != "development":
        raise ValueError("Evaluation only")

    def rename(text):
        return " ".join(RENAMED_VERBS.get(word, word) for word in text.split())

    return replace(row, prompt=rename(row.prompt), records=tuple(map(rename, row.records)))


def three_hops(index):
    """Cross all three link assignments, with the same words and fact order."""
    rng = Random(index)
    a, b, c, d = rng.sample(PEOPLE, 4)
    names = ((a, b), (c, d), tuple(rng.sample(ITEMS, 2)), tuple(rng.sample(COLORS[::2], 2)))
    order = rng.sample(range(6), 6)
    for flips in product((0, 1), repeat=3):
        statements = []
        for j, rel in enumerate(("saw the", "has the", "is")):
            for i in range(2):
                statements.append(f"The {names[j][i]} {rel} {names[j + 1][i ^ flips[j]]}.")
        yield Example(
            Scope(f"walk/development/{index}", "development"),
            tuple(statements[k] for k in order),
            f"The color of the item the person the {a} saw has is",
            names[3][sum(flips) % 2],
        )


def validate(stats, arm, seed, archive):
    if (
        (stats["arm"], stats["seed"]) != (arm, seed)
        or stats["parameters"] != (2004481 if arm == "v414" else 2007617)
        or stats["stream"] != archive["runs"][f"{seed}_v414"]["stream"]
        or any(stats[k] != archive["schedule"][k] for k in ("size", "loops", "steps", "counts", "tokenizer"))
    ):
        raise ValueError("Unmatched seed, data, parameters or schedule")
    if arm == "v414" and stats["fingerprint"] != archive["runs"][f"{seed}_v414"]["fingerprint"]:
        raise ValueError("Unverified reference checkpoint")


def columns(generator, transform=lambda row: row):
    cases = zip(*(generator(i) for i in range(START, START + N)), strict=True)
    return [[transform(row) for row in col] for col in cases]


def transfer(model, tok):
    triples = zip(*(three_hops(i) for i in range(THREE_START, THREE_START + THREE_N)), strict=True)
    return dict(
        renamed_direct=score_columns(model, tok, columns(direct_pairs, rename_verbs)),
        renamed_composed=score_columns(model, tok, columns(competing_pair, rename_verbs)),
        three=score_columns(model, tok, list(triples)),
    )


def crossed(index):
    """Require both verbs under each assignment, preventing a default-verb shortcut."""
    pair = competing_pair(index)
    for i, row in enumerate(pair):
        yield row
        yield replace(row, prompt=row.prompt.replace(" has ", " saw "), answer=pair[1 - i].answer)


def partial_path(row, hops):
    """Ask for one of the earlier endpoints in the same three-link world."""
    if row.scope.split != "development" or hops not in (1, 2):
        raise ValueError("Expected a development prefix of one or two hops")
    person = current = row.prompt.split()[-4]
    for verb in ("saw", "has")[:hops]:
        (sentence,) = [s for s in row.records if s.startswith(f"The {current} {verb} ")]
        current = sentence.split()[-1][:-1]
    prompt = f"The {person} saw the" if hops == 1 else f"The item the person the {person} saw has"
    return replace(row, prompt=prompt, answer=current)


def cross(model, tok):
    out = {}
    for name, transform in (
        ("both", lambda r: r),
        ("novel", rename_verbs),
        ("synonym", lambda r: variant(r, "synonym")),
    ):
        out[name] = score_columns(model, tok, columns(crossed, transform))
    triples = list(zip(*(three_hops(i) for i in range(THREE_START, THREE_START + THREE_N)), strict=True))
    for hop in (1, 2):
        out[f"stop_{hop}"] = score_columns(model, tok, [[partial_path(r, hop) for r in col] for col in triples])
    return out


def confirm(model, tok):
    """Additional unseen worlds. Count only cases with all 24 answers correct."""
    triples = list(zip(*(three_hops(i) for i in range(CONFIRM_START, CONFIRM_START + THREE_N)), strict=True))
    results = {}
    for control in (None, "specific"):
        with patch.object(model.cell.binding.walk, "control", control):
            groups = [[partial_path(r, hop) for r in col] for hop in (1, 2) for col in triples]
            results[control or "native"] = score_columns(model, tok, groups + triples)
    return results


def controls(model, tok, arm, seed):
    """Intervene only in frozen models, using the same worlds as the fresh direct probes."""
    walk = model.cell.binding.walk
    direct = columns(direct_pairs)
    composed = columns(competing_pair)
    initial = fresh(arm, seed).cell.binding.walk.to(model.cell.P.weight.device)
    out = {}
    for name in ("flat", "stop", "off", "reset"):
        change = (
            patch.object(model.cell.binding, "walk", initial)
            if name == "reset"
            else patch.object(walk, "control", name)
        )
        with change:
            out[name] = {
                k: score_columns(model, tok, group)["strict"]
                for k, group in (("direct", direct), ("composed", composed))
            }
    return out


@torch.inference_mode()
def run(path, tok, arm, seed, archive, screen, device):
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    if screen in ("memory", "capacity", "cross", "specific", "confirm"):
        device = "cpu"
    if screen in SCREENS:
        result = evaluate_model(model, tok, screen, device)
    elif screen == "transfer":
        result = transfer(model.to(device), tok)
    elif screen == "confirm" and arm in WALK_ARMS:
        result = confirm(model, tok)
    elif screen == "specific" and arm in WALK_ARMS:
        model.to(device)
        with patch.object(model.cell.binding.walk, "control", "specific"):
            result = cross(model, tok)
            result["three"] = transfer(model, tok)["three"]
    elif screen == "cross":
        result = cross(model.to(device), tok)
    elif screen == "paths":
        traces = progression(model.to(device), tok)
        result = {k: v["pairs"] for k, v in traces.items()}
    elif screen == "controls" and arm in WALK_ARMS:
        result = controls(model.to(device), tok, arm, seed)
    else:
        raise ValueError("Invalid screen")
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Weights changed on replay")
    return dict(stats=stats, device=device, screen=screen, result=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    p.add_argument(
        "--screens",
        nargs="+",
        choices=(*SCREENS, "paths", "controls", "transfer", "cross", "specific", "confirm"),
        default=(*SCREENS, "paths", "controls", "transfer", "cross", "specific", "confirm"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    archive = json.loads(Path("reports/bi_liquid_v414.json").read_text())
    tok = load(args.tokenizer)
    args.root.mkdir(exist_ok=True, parents=True)
    for seed, arm, screen in product(args.seeds, args.arms, args.screens):
        if arm == "v414" and screen not in ("transfer", "paths", "cross"):
            continue
        dest = args.root / f"{seed}_{arm}.{screen}"
        if dest.exists():
            continue
        folder = args.reference if arm == "v414" else args.root
        result = run(folder / str(seed) / f"{arm}.pt", tok, arm, seed, archive, screen, args.device)
        with dest.open("x", encoding="utf8") as out:
            json.dump(result, out, allow_nan=False)
        print(seed, arm, screen, result["result"], flush=True)
