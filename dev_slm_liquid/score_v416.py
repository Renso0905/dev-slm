"""Frozen CPU comparisons of native, gated and trajectory readers on identical synthetic worlds."""

import argparse
import json
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch

from dev_slm.eval.generalization import _fingerprint

from .readout_trace import prepare
from .report_v414 import check_memory
from .score_v413 import START, N, check_holdouts, proper_name, variant
from .score_v414 import capacity, memory
from .score_v415 import CONFIRM_START, RENAMED_VERBS, THREE_N, columns, crossed, partial_path, rename_verbs, three_hops
from .study_v412 import SEEDS, SELECT_ARMS, restore
from .supplied import load, target
from .supplied_eval import generate
from .verify_paths import direct_pairs

ARMS = ("v415", "specific", *SELECT_ARMS)
COUNTS = {"v415": 2007617, "v416a": 2009665, "v416b": 2012225, "v416c": 2012225}
DEPTHS = ("person", "item", "color")
TESTS = {
    "direct": (direct_pairs, lambda r: r),
    "names": (direct_pairs, proper_name),
    "reworded": (direct_pairs, lambda r: variant(r, "reworded")),
    "synonym": (direct_pairs, lambda r: variant(r, "synonym")),
    "composed": (crossed, lambda r: r),
    "renamed_composed": (crossed, rename_verbs),
    "synonym_composed": (crossed, lambda r: variant(r, "synonym")),
}


def validate(stats, arm, seed, archive):
    source = "v415" if arm == "specific" else arm
    if (
        arm not in ARMS
        or seed not in SEEDS
        or (stats["arm"], stats["seed"]) != (source, seed)
        or stats["parameters"] != COUNTS[source]
        or stats["stream"] != archive["stream"]
        or any(stats[k] != archive["schedule"][k] for k in ("size", "loops", "steps", "counts", "tokenizer"))
        or (source == "v415" and stats["fingerprint"] != archive["runs"][f"{seed}_v415"]["fingerprint"])
    ):
        raise ValueError("Checkpoint, training budget or reference mismatch")


def strict_hits(model, tok, cases):
    hits = []
    for col in cases:
        predicted = []
        for i in range(0, len(col), 40):
            predicted.extend(generate(model, tok, col[i : i + 40]))
        hits.append([word == target(tok, r.answer)[0] for word, r in zip(predicted, col, strict=True)])
    return torch.tensor(hits).all(0)


def depth_groups():
    triples = list(zip(*(three_hops(i) for i in range(CONFIRM_START, CONFIRM_START + THREE_N)), strict=True))
    return [[[partial_path(r, hop) for r in col] for col in triples] for hop in (1, 2)] + [triples]


@torch.inference_mode()
def evaluate(path, tok, arm, seed, archive):
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    control = "specific" if arm == "specific" else None
    with patch.object(model.cell.binding.walk, "control", control):
        results = {}
        for name, (generator, transform) in TESTS.items():
            results[name] = int(strict_hits(model, tok, columns(generator, transform)).sum())
        by_depth = [strict_hits(model, tok, group) for group in depth_groups()]
        results.update({k: int(v.sum()) for k, v in zip(DEPTHS, by_depth, strict=True)})
        results["joint"] = int(torch.stack(by_depth).all(0).sum())
        print(seed, arm, results, flush=True)
        retention = memory(model, tok)
        check_memory(retention)
        full = capacity(model, tok)
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Weights changed during evaluation")
    return dict(
        fingerprint=stats["fingerprint"],
        parameters=stats["parameters"],
        strict=results,
        memory=retention,
        capacity=full,
    )


@torch.inference_mode()
def trace_batch(model, tok, examples):
    """Read top source IDs before and after selection. No decoder or label access until scoring."""
    if model.training or any(e.scope.split != "development" for e in examples):
        raise ValueError("Only frozen development queries")
    x, rows, allow, mem = prepare(model, tok, examples)
    captured = []

    def capture(module, args, result):
        raw = args[0][:, -1, :, 32:].flip(1)
        paths = torch.cat((raw, result[:, -1:]), 1)
        captured.append(mem.sources.ids.gather(1, paths.argmax(-1)))

    with model.cell.binding.selector.register_forward_hook(capture):
        model.forward_hidden(
            x,
            encoded_mem=mem,
            num_loops=4,
            rows=rows,
            attention_allow_mask=allow,
            use_cache=True,
            pointer_features=True,
        )
    (pred,) = captured
    gold = torch.tensor([target(tok, r.answer)[0] for r in examples])
    hits = pred == gold[:, None]
    return torch.stack((hits[:, :-1].any(1), hits[:, -1]), 1)


def diagnose(path, tok, arm, seed, archive):
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    groups = dict(zip(DEPTHS, depth_groups(), strict=True))
    for name in ("reworded", "synonym", "renamed_composed"):
        groups[name] = columns(*TESTS[name])
    result = {}
    for name, group in groups.items():
        rows = [torch.cat([trace_batch(model, tok, col[j : j + 40]) for j in range(0, len(col), 40)]) for col in group]
        any_pass, selected = torch.stack(rows).all(0).sum(0).tolist()
        result[name] = dict(any_pass=any_pass, selected=selected)
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Weights changed on trace")
    print(seed, arm, result, flush=True)
    return dict(fingerprint=stats["fingerprint"], pointer=result)


def hard_control(path, tok, arm, seed, archive):
    """Post-hoc diagnostic. Send a single winning path through the ordinary Coda."""
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    with patch.object(model.cell.binding.selector, "control", "hard"):
        by_depth = [strict_hits(model, tok, group) for group in depth_groups()]
        result = {k: int(v.sum()) for k, v in zip(DEPTHS, by_depth, strict=True)}
        result["joint"] = int(torch.stack(by_depth).all(0).sum())
        for name in ("reworded", "composed", "renamed_composed"):
            result[name] = int(strict_hits(model, tok, columns(*TESTS[name])).sum())
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Weights changed during hard selection")
    print(seed, arm, result, flush=True)
    return dict(fingerprint=stats["fingerprint"], hard=result)


def lexical_control(path, tok, arm, seed, archive):
    """Post-hoc negative control. Score the same answers against both possible verb mappings."""
    model, stats = restore(path)
    validate(stats, arm, seed, archive)
    control = "specific" if arm == "specific" else None
    scores = {}
    with patch.object(model.cell.binding.walk, "control", control):
        for name in ("synonym", "synonym_composed"):
            prompts = columns(*TESTS[name])
            answers = []
            for col in prompts:
                answers.append(
                    [
                        v if v is not None else -1
                        for i in range(0, len(col), 40)
                        for v in generate(model, tok, col[i : i + 40])
                    ]
                )
            predictions = torch.tensor(answers)
            gold = torch.tensor([[target(tok, r.answer)[0] for r in col] for col in prompts])
            scores[name] = compare_assignments(predictions, gold)
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Weights changed during substitution test")
    print(seed, arm, scores, flush=True)
    return dict(fingerprint=stats["fingerprint"], mappings=scores)


def compare_assignments(predictions, gold):
    # Both generators alternate the two query verbs, then reverse the records.
    swapped = gold[[1, 0, 3, 2]]
    if predictions.shape != gold.shape or (gold == swapped).any():
        raise ValueError("Expected distinct balanced assignments")
    return dict(
        intended=int((predictions == gold).all(0).sum()),
        reversed=int((predictions == swapped).all(0).sum()),
    )


def check_diagnostics(run):
    """Do not allow partial or inconsistent diagnostics into a completed scorecard."""
    if set(run["pointer"]) != {*DEPTHS, "reworded", "synonym", "renamed_composed"}:
        raise ValueError("Incomplete trajectory")
    for name, result in run["pointer"].items():
        if set(result) != {"any_pass", "selected"} or not all(
            0 <= n <= (N if name in TESTS else THREE_N) for n in result.values()
        ):
            raise ValueError("Invalid pointer count")
    hard = run["hard"]
    if (
        set(hard) != {*DEPTHS, "joint", "reworded", "composed", "renamed_composed"}
        or not all(0 <= v <= (N if k in TESTS else THREE_N) for k, v in hard.items())
        or hard["joint"] > min(hard[k] for k in DEPTHS)
    ):
        raise ValueError("Invalid hard selection scores")


def combine(root, archive, tok):
    runs = {}
    totals = {}
    for arm in ARMS:
        sums = dict.fromkeys((*TESTS, *DEPTHS, "joint"), 0)
        for seed in SEEDS:
            key = f"{seed}_{arm}"
            run = json.loads((root / f"{key}.json").read_text())
            if run["key"] != key or run["parameters"] != COUNTS["v415" if arm == "specific" else arm]:
                raise ValueError("Wrong arm or seed")
            if arm in ("v415", "specific") and run["fingerprint"] != archive["runs"][f"{seed}_v415"]["fingerprint"]:
                raise ValueError("Mismatched reference")
            check_memory(run["memory"])
            scores = run["strict"]
            if scores.keys() != sums.keys() or scores["joint"] > min(scores[k] for k in DEPTHS):
                raise ValueError("Incomplete evaluation")
            for name in sums:
                if not 0 <= scores[name] <= (N if name in TESTS else THREE_N):
                    raise ValueError("Impossible score")
                sums[name] += scores[name]
            if arm in SELECT_ARMS:
                trace = json.loads((root / f"{key}.trace").read_text())
                if trace["key"] != key or trace["fingerprint"] != run["fingerprint"]:
                    raise ValueError("Wrong trajectory checkpoint")
                run["pointer"] = trace["pointer"]
                hard = json.loads((root / f"{key}.hard").read_text())
                if hard["key"] != key or hard["fingerprint"] != run["fingerprint"]:
                    raise ValueError("Wrong hard selection checkpoint")
                run["hard"] = hard["hard"]
                check_diagnostics(run)
            lexical = json.loads((root / f"{key}.lexical").read_text())
            if lexical["key"] != key or lexical["fingerprint"] != run["fingerprint"]:
                raise ValueError("Wrong substitution checkpoint")
            for name in ("synonym", "synonym_composed"):
                check = lexical["mappings"][name]
                if check["intended"] != scores[name] or not 0 <= check["reversed"] <= N - scores[name]:
                    raise ValueError("Inconsistent mapping replay")
                run.setdefault("reversed", {})[name] = check["reversed"]
            runs[key] = run
        totals[arm] = sums
    distinct = {v["fingerprint"] for v in runs.values()}
    if len(distinct) != len(SEEDS) * (len(ARMS) - 1):
        raise ValueError("Weights reused outside the gate control")
    return dict(
        protocol="baca-v416-1",
        device="cpu",
        schedule=archive["schedule"],
        stream=archive["stream"],
        held_out_token_count=check_holdouts(tok, extra_words=RENAMED_VERBS.values()),
        seeds=SEEDS,
        four_edits=dict(start=START, worlds=N),
        eight_edits=dict(start=CONFIRM_START, worlds=THREE_N),
        totals=totals,
        runs=runs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--combine", type=Path)
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--lexical", action="store_true")
    mode.add_argument("--hard", action="store_true")
    args = p.parse_args()
    tok = load(args.tokenizer)
    archive = json.loads(Path("reports/bi_liquid_v415.json").read_text())
    if args.combine:
        report = combine(args.root, archive, tok)
        with args.combine.open("x", encoding="utf8") as f:
            f.write("{\n")
            for key, value in report.items():
                if key != "runs":
                    f.write(f'  "{key}": {json.dumps(value, allow_nan=False)},\n')
            f.write('  "runs": {\n')
            f.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in report["runs"].items()))
            f.write("\n  }\n}\n")
    else:
        args.root.mkdir(exist_ok=True, parents=True)
        for seed, arm in product(args.seeds, args.arms):
            source = arm if arm in SELECT_ARMS else "v415"
            folder = args.root if arm in SELECT_ARMS else args.reference
            key = f"{seed}_{arm}"
            if (args.trace or args.hard) and arm not in SELECT_ARMS:
                continue
            suffix, runner = ("trace", diagnose) if args.trace else ("json", evaluate)
            if args.hard:
                suffix, runner = "hard", hard_control
            if args.lexical:
                suffix, runner = "lexical", lexical_control
            out = args.root / f"{key}.{suffix}"
            if out.exists():
                continue
            result = runner(folder / str(seed) / f"{source}.pt", tok, arm, seed, archive)
            with out.open("x", encoding="utf8") as f:
                json.dump(dict(key=key, **result), f, allow_nan=False)
            print(key, "complete", flush=True)
