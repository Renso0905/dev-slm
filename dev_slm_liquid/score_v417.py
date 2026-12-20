"""Matched v4.1.7 study and frozen interventions, issue #60."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .report_v414 import check_memory
from .score_v413 import variant
from .score_v414 import capacity, memory
from .score_v415 import columns
from .score_v416 import DEPTHS, TESTS, depth_groups, strict_hits, trace_batch
from .study_v412 import SEEDS, restore
from .supplied import load
from .verify_paths import direct_pairs

REFERENCE = Path("reports/bi_liquid_v416.json")
ARMS = ("v417", "legacy", "ungated", "context", "scrambled", "retrofit")
BASELINE = ("v415", "specific", "v416a", "v416b", "v416c")
EXTRA = ("both", "new_frame", "unexposed")
PROBES = (*TESTS, *EXTRA)


def transfer(row, name):
    if row.scope.split != "development":
        raise ValueError("Development only")
    if name == "both":
        return variant(variant(row, "reworded"), "synonym")
    if name == "new_frame":
        return replace(row, prompt=variant(row, "reworded").prompt.replace("The item", "The object"))
    if name == "unexposed":
        return replace(row, prompt=row.prompt.replace(" saw ", " spotted ").replace(" has ", " possesses "))
    raise ValueError("Unknown transfer panel")


def validate(stats, seed, archive):
    if (
        seed not in SEEDS
        or (stats["seed"], stats["arm"]) != (seed, "v417")
        or stats["parameters"] != 2009665
        or stats["stream"] != archive["stream"]
        or any(stats[k] != archive["schedule"][k] for k in ("steps", "size", "counts", "tokenizer", "loops"))
    ):
        raise ValueError("Wrong model, seed or teaching budget")


def depth_scores(model, tok):
    groups = depth_groups()
    by_depth = [strict_hits(model, tok, group) for group in groups]
    scores = {name: int(hits.sum()) for name, hits in zip(DEPTHS, by_depth, strict=True)}
    scores["joint"] = int(torch.stack(by_depth).all(0).sum())
    return scores


@torch.inference_mode()
def evaluate(folder, tok, arm, seed, archive, prior=None):
    model, stats = restore(folder / str(seed) / "v417.pt")
    validate(stats, seed, archive)
    result = dict(arm=arm, seed=seed, fingerprint=stats["fingerprint"], parameters=stats["parameters"])
    if arm == "retrofit":
        if prior is None:
            raise ValueError("Supply a v4.1.6 checkpoint root")
        baseline, frozen = restore(prior / str(seed) / "v416a.pt")
        if frozen["fingerprint"] != archive["runs"][f"{seed}_v416a"]["fingerprint"]:
            raise ValueError("Incorrect v4.1.6 A checkpoint")
        model.load_state_dict(baseline.state_dict(), strict=True)
        result["fingerprint"] = _fingerprint(model)
        if result["fingerprint"] != frozen["fingerprint"]:
            raise ValueError("Unexpected parameter transfer")
    elif arm == "legacy":
        model.pointer.evidence_output = False
    elif arm == "ungated":
        model.cell.binding.walk.specific = False
    elif arm in ("context", "scrambled"):
        from .context_v417 import attach

        result["exposure"] = attach(model, tok, arm)
    elif arm != "v417":
        raise ValueError("Unknown comparison")
    before = _fingerprint(model)
    scores = depth_scores(model, tok)
    panels = PROBES if arm not in ("legacy", "ungated") else ("direct", "composed", "renamed_composed", "reworded")
    for name in panels:
        cases = columns(*TESTS[name]) if name in TESTS else columns(direct_pairs, lambda r: transfer(r, name))
        scores[name] = int(strict_hits(model, tok, cases).sum())
    result["strict"] = scores
    print(seed, arm, scores, flush=True)
    if arm == "v417":
        result["memory"] = memory(model, tok)
        check_memory(result["memory"])
        result["capacity"] = capacity(model, tok)
        result["selected_person"] = int(
            torch.stack([trace_batch(model, tok, group)[:, 1] for group in depth_groups()[0]]).all(0).sum()
        )
    if _fingerprint(model) != before:
        raise ValueError("Evaluation changed the model")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if "retrofit" in args.arms and args.prior is None:
        parser.error("Retrofit requires --prior pointing to the v4.1.6 checkpoint root")
    reference = json.loads(REFERENCE.read_text())
    tokenizer = load(args.tokenizer)
    for s in args.seeds:
        for a in args.arms:
            suffix = ".exact" if a in ("context", "scrambled") else ""
            dest = args.root / f"{s}_{a}{suffix}.json"
            if dest.exists():
                continue
            run = evaluate(args.root, tokenizer, a, s, reference, args.prior)
            with dest.open("x", encoding="utf8") as f:
                json.dump(run, f, allow_nan=False)
            print(s, a, "complete", flush=True)
