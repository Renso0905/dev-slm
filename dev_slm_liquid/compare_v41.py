"""Independent matched v4 and v4.1 screens. No derived targets or benchmark access."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .binding import V4, V41
from .compare_v4 import BUDGET, visible_batch
from .model import scratch
from .supplied import LOOPS, TOKENIZER, fit, load

DESIGNS = {"v4": V4(), "v41": V41(), "action": V41(addressing="action"), "penalty": V41()}
SEEDS = (1701, 1702, 1703)


def fresh(arm, seed):
    return scratch("BACA", seed=seed, gain=0.125, design=DESIGNS[arm])


def restore(path, arm, seed, device="cpu"):
    data = torch.load(path, weights_only=True, map_location="cpu")
    m = fresh(arm, seed)
    m.load_state_dict(data["weights"], strict=True)
    stats = data["stats"]
    if (stats["arm"], stats["seed"], stats["loops"], stats["tokenizer"], stats["parameters"], stats["fingerprint"]) != (
        arm,
        seed,
        LOOPS,
        TOKENIZER,
        sum(p.numel() for p in m.parameters()),
        _fingerprint(m),
    ):
        raise ValueError("Mismatched v4.1 experiment snapshot")
    return m.to(device).eval(), stats


def train(tok, folder, task, seed, steps, size, device):
    if task not in ("buttons", "facts", "joint") or (task == "joint" and steps % 4):
        raise ValueError("Joint training requires complete four-update cycles")
    folder.mkdir(parents=True, exist_ok=False)
    arms = tuple(DESIGNS) if task == "buttons" else ("v4", "v41")
    models = {name: fresh(name, seed) for name in arms}
    shared = {k: t.clone() for k, t in models["v4"].state_dict().items()}
    budget = None
    for name in arms:
        model = models.pop(name)
        weights = model.state_dict()
        if any(not torch.equal(t, weights[k]) for k, t in shared.items()):
            raise ValueError("Mismatched shared tensors")
        path = folder / (name + ".pt")
        print(task, seed, name, model.counts()["train_total"], flush=True)
        if task == "facts":
            fit(model, tok, name, device, steps, size, path, visible_batch)
        else:
            from .buttons_v41 import train_buttons

            train_buttons(model, tok, name, device, steps, size, path, joint=task == "joint")
        del model
        _, stats = restore(path, name, seed)
        current = {k: stats[k] for k in BUDGET}
        if budget is not None and budget != current:
            raise ValueError("Unmatched stream or budget")
        budget = current


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("task", choices=("facts", "buttons", "joint"))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--size", type=int, default=8)
    args = p.parse_args()
    if args.steps < 2 or args.steps % 2 or args.size < 2 or args.size % 2:
        p.error("Use even positive batches and steps")
    tok = load(args.tokenizer)
    for seed in args.seeds:
        train(tok, args.folder / args.task / str(seed), args.task, seed, args.steps, args.size, args.device)
