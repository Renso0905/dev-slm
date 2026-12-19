"""Phase 1B. Compare frozen U and D pairs to the original supplied-evidence experiment."""

import argparse
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .supplied import fresh, load, target
from .supplied_eval import cases, generate, matched, restore, run

SEEDS = (1701, 1702, 1703, 1704, 1705)
BUDGET = ("steps", "size", "stream", "input_positions", "evidence_tokens", "ntp_targets", "loops", "tokenizer")


def ownership_variants(world):
    """Permute the three objects in place, keeping the question and all color records fixed."""
    owners = [r.split()[1] for r in world.records if " has " in r]
    items = [r.split()[-1][:-1] for r in world.records if " has " in r]
    paint = {r.split()[1]: r.split()[-1][:-1] for r in world.records if " is " in r}
    person = world.prompt.split()[-2]
    for order in permutations(items):
        assigned = dict(zip(owners, order, strict=True))
        records = tuple(
            f"The {r.split()[1]} has the {assigned[r.split()[1]]}." if " has " in r else r for r in world.records
        )
        yield replace(world, records=records, answer=paint[assigned[person]])


def balanced(model, tok, count):
    before = _fingerprint(model)
    rows = [row for world in cases("base", count) for row in ownership_variants(world)]
    guesses = []
    for start in range(0, len(rows), 24):
        guesses.extend(generate(model, tok, rows[start : start + 24]))
    correct = [guess == target(tok, row.answer)[0] for guess, row in zip(guesses, rows, strict=True)]
    if _fingerprint(model) != before:
        raise RuntimeError("Ownership evaluation changed the model")
    groups = range(0, len(rows), 6)
    return dict(
        correct=sum(correct),
        all_six=sum(all(correct[i : i + 6]) for i in groups),
        constant=sum(guesses[i] is not None and len(set(guesses[i : i + 6])) == 1 for i in groups),
    )


def initialization(seed):
    u = fresh("U", init_seed=seed)
    d = fresh("D", init_seed=seed)
    shared, full = u.state_dict(), d.state_dict()
    if any(not torch.equal(t, full[k]) for k, t in shared.items()):
        raise ValueError("Different shared initialization")
    return dict(shared_tensors=len(shared), shared_fingerprint=_fingerprint(u))


def check_pair(stats, seed, reference):
    matched(stats)
    for arm in ("U", "D"):
        row = stats[arm]
        if row["seed"] != seed or row["parameters"] != reference[arm]["parameters"]:
            raise ValueError("Unexpected seed or parameter count")
        for key in BUDGET:
            if row[key] != reference[arm][key]:
                raise ValueError(f"Phase 1 mismatch for {key}")


def evaluate_pair(tok, folder, seed, reference):
    count = reference["worlds"]
    pair = initialization(seed)
    report = run(tok, folder, count)
    check_pair(report["training"], seed, reference["training"])
    if seed == SEEDS[0] and report != reference:
        raise ValueError("Original scorecard did not reproduce")
    for arm in ("U", "D"):
        model, stats = restore(folder, arm, "cuda")
        if stats != report["training"][arm]:
            raise ValueError("Checkpoint changed between evaluations")
        pair[arm] = dict(
            fingerprint=stats["fingerprint"],
            final_mean_nll=stats["curve"][-1]["mean_nll"],
            initial=report["initial"][arm],
            results=report["results"][arm],
            balanced=balanced(model, tok, count),
        )
    return pair


def scorecard(pairs, reference):
    training = reference["training"]
    if set(pairs) != set(SEEDS):
        raise ValueError("Incomplete replication")
    if len({p["shared_fingerprint"] for p in pairs.values()}) != len(pairs):
        raise ValueError("Repeated shared initialization")
    return dict(
        protocol="supplied-1b-replication",
        original_seed=SEEDS[0],
        worlds=reference["worlds"],
        assignments_per_world=6,
        budget={k: training["U"][k] for k in BUDGET},
        parameters={arm: training[arm]["parameters"] for arm in ("U", "D")},
        pairs={seed: pairs[seed] for seed in SEEDS},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    baseline = json.loads(Path("reports/supplied_phase1.json").read_text(encoding="utf-8"))
    tokenizer = load(args.tokenizer)
    evaluations = {}
    for s in SEEDS:
        directory = args.original if s == SEEDS[0] else args.root / str(s)
        evaluations[s] = evaluate_pair(tokenizer, directory, s, baseline)
    results = scorecard(evaluations, baseline)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
