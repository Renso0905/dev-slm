"""Read-only verification of the pinned v4 and v4.1 development snapshots (issue 60)."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v41 import BUDGET, DESIGNS, SEEDS, restore
from .supplied import load


def checked(root, task, seed, name, record, device):
    base = "v41gpu" if task == "buttons" else "v41"
    model, s = restore(root / base / task / str(seed) / (name + ".pt"), name, seed, device)
    if any(s[k] != record["budget"][k] for k in BUDGET) or s["fingerprint"] != record["results"][name]["fingerprint"]:
        raise ValueError("Unmatched stream or snapshot")
    registered = sum(p.numel() for p in model.parameters())
    inference = sum(p.numel() for p in model.inference_parameters())
    ids = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    if (
        registered != inference
        or not registered < 2_000_000
        or len(set(ids)) != len(ids)
        or set(ids) != {id(p) for p in model.parameters()}
    ):
        raise ValueError("Parameter coverage or budget mismatch")
    return model, s["fingerprint"]


def run(tokenizer, root, folder, screen, device):
    tok = load(tokenizer)
    prior = json.loads((Path(__file__).resolve().parents[1] / "reports" / "bi_liquid_v41.json").read_text())["tasks"]
    dest = folder / screen
    dest.mkdir(parents=True, exist_ok=False)
    if screen == "direct":
        from .verify_paths import direct as evaluate
    elif screen in ("facts", "full"):
        from .verify_paths import evaluate
    else:
        from .verify_actions import evaluate
    for task in (("buttons" if screen == "buttons" else "facts"), "joint"):
        arms = tuple(DESIGNS) if task == "buttons" else ("v4", "v41")
        for seed in (1701,) if task == "joint" else SEEDS:
            for name in arms:
                if screen == "full" and name != "v41":
                    continue
                record = prior[task][str(seed)]
                model, before = checked(root, task, seed, name, record, device)
                with torch.inference_mode():
                    if screen == "full":
                        from .verify_paths import address_check

                        data = evaluate(model, tok, exploratory=True)
                        # CPU exact comparison avoids order-dependent CUDA scatter_add for duplicate IDs.
                        data["unstructured"] = address_check(model.cpu(), tok)
                        model.to(device)
                    else:
                        data = evaluate(model, tok)
                if before != _fingerprint(model):
                    raise RuntimeError("Snapshot changed during evaluation")
                result = dict(task=task, arm=name, seed=seed, device=device, fingerprint=before, measures=data)
                with (dest / f"{task}_{seed}_{name}.json").open("x", encoding="utf8") as f:
                    json.dump(result, f, allow_nan=False, indent=2)
                print("verified", task, seed, name, flush=True)
                del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("checkpoints", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("screen", choices=("facts", "buttons", "full", "direct"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    run(a.tokenizer, a.checkpoints, a.output, a.screen, a.device)
