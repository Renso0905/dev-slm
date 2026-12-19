"""Matched from-scratch comparison on visible record continuations. Derived answers are evaluation only."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.data.development_sources import TOKENIZER
from dev_slm.eval.generalization import _fingerprint

from .architecture import DEFAULT
from .binding import V4
from .model import scratch
from .relational import V3
from .supplied import LOOPS, example, fit, load
from .supplied_eval import score

DESIGNS = {"U": DEFAULT, "D": V3(), "V4": V4()}
BUDGET = ("steps", "size", "stream", "input_positions", "evidence_tokens", "ntp_targets", "seed", "loops", "tokenizer")


def fresh(arm, seed):
    return scratch("U" if arm == "U" else "BACA", seed=seed, gain=0.125, design=DESIGNS[arm])


def visible_batch(step, size, steps):
    if not 0 <= step < steps or size < 1:
        raise ValueError("Invalid batch")
    # Only direct, visible statements. No inverse, composed, missing-link or intervention labels.
    task = "item" if step % 2 else "owner"
    batch = [example(step * size + i, task) for i in range(size)]
    if any(f"{e.prompt} {e.answer}." not in e.records for e in batch):
        raise ValueError("Target is absent from visible evidence")
    return batch


def check_budget(stats):
    if set(stats) != set(DESIGNS):
        raise ValueError("Incomplete comparison")
    for key in BUDGET:
        if len({s[key] for s in stats.values()}) != 1:
            raise ValueError(f"Unmatched {key}")


def restore(folder, arm, device="cpu"):
    saved = torch.load(folder / f"{arm}.pt", map_location="cpu", weights_only=True)
    s = saved["stats"]
    model = fresh(arm, s["seed"])
    model.load_state_dict(saved["weights"], strict=True)
    if (
        s["arm"] != arm
        or s["tokenizer"] != TOKENIZER
        or s["loops"] != LOOPS
        or s["parameters"] != model.counts()["inference_total"]
        or s["fingerprint"] != _fingerprint(model)
    ):
        raise ValueError("Checkpoint mismatch")
    return model.to(device).eval(), s


def compare(tok, folder, *, seed, steps, size, worlds, device):
    if min(steps, size, worlds) < 1 or steps % 2:
        raise ValueError("Use an even number of updates and positive sizes")
    models = {arm: fresh(arm, seed) for arm in DESIGNS}
    shared = dict(models["U"].named_parameters())
    active = {id(x) for x in models["U"].inference_parameters()}
    names = [k for k, p in shared.items() if id(p) in active]
    for arm, model in models.items():
        weights = dict(model.named_parameters())
        if any(not torch.equal(weights[name], shared[name]) for name in names):
            raise ValueError(f"Different shared initialization for {arm}")
    folder.mkdir(parents=True, exist_ok=False)
    stats, results = {}, {}
    for arm in DESIGNS:
        fit(models.pop(arm), tok, arm, device, steps, size, folder / f"{arm}.pt", visible_batch)
        model, stats[arm] = restore(folder, arm, device)
        results[arm] = score(model, tok, worlds)
        del model
    check_budget(stats)
    report = dict(
        protocol="visible-records-v4-1",
        shared_inference_tensors=len(names),
        worlds=worlds,
        device=device,
        training=stats,
        results=results,
    )
    with (folder / "comparison.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--worlds", type=int, default=120)
    args = p.parse_args()
    report = compare(
        load(args.tokenizer),
        args.output,
        seed=args.seed,
        steps=args.steps,
        size=args.size,
        worlds=args.worlds,
        device=args.device,
    )
    print(args.output / "comparison.json")
