"""Paired post-export language diagnostics on continuation-held-out story windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import ARMS, SEEDS, load_bundle
from .nextlat_v49 import BATCH, HOLDOUT, STEPS, WIDTH, digest, losses, windows
from .study_v4111 import filtered
from .supplied import load


def verb_mask(rows, table):
    """Predict the token following a whole known predicate form. No POS labels."""
    b, size = rows.shape
    starts = torch.arange(size - 1, device=rows.device).expand(b, -1)
    keys = table.words(rows, starts, torch.ones(b, size - 1, size, device=rows.device, dtype=torch.bool))
    first = ~table.continuation[rows[:, :-1]]
    known = first & table.lookup(keys).ne(0).any(-1)
    last_onset = torch.where(first, starts, 0).cummax(1).values
    return known.gather(1, last_onset) & ~table.continuation[rows[:, 1:]]


def paired_delta(delta, mask):
    """Resample whole passages with the same draw for every seed and arm."""
    if delta.ndim != 3 or delta.shape[1:] != mask.shape or not mask.any():
        raise ValueError("Expected nonempty paired passages")
    per_story = (delta.double().mean(0) * mask).sum(1).numpy()
    counts = mask.sum(1).numpy()
    draw = np.random.default_rng(49).integers(0, len(counts), size=(10000, len(counts)))
    sizes = counts[draw].sum(1)
    samples = per_story[draw].sum(1)[sizes > 0] / sizes[sizes > 0]
    return dict(
        tokens_per_seed=int(counts.sum()),
        stories=int((counts > 0).sum()),
        by_seed=delta.double()[:, mask].mean(1).tolist(),
        mean=float(per_story.sum() / counts.sum()),
        interval95=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


@torch.inference_mode()
def compare(out, tok, cache):
    train, test = windows(*filtered(None, cache), tok, STEPS * BATCH, HOLDOUT, WIDTH)
    results = {}
    mask = None
    heldout = digest(test)
    train_id = digest(train)
    for seed in SEEDS:
        folder = out / str(seed)
        for arm in ARMS:
            model = load_bundle(folder / f"{arm}.pt", arm=arm, device="cuda")
            stats = json.loads((folder / f"{arm}.language.json").read_text())
            if (
                stats["fingerprint"] != _fingerprint(model)
                or stats["holdout"] != heldout
                or (arm != "v49" and stats["training"]["stream"] != train_id)
            ):
                raise ValueError("Mismatched language comparison")
            current = verb_mask(test.cuda(), model.cell.binding.walk.predicates).cpu()
            if mask is not None and not torch.equal(current, mask):
                raise ValueError("Predicate coverage changed")
            mask = current
            ce = torch.cat([losses(model, b.cuda())[0].cpu() for b in test.split(BATCH)])
            if abs(float(ce.mean()) - stats["evaluation"]["nll"]) > 1e-5:
                raise ValueError("Language replay drift")
            results[seed, arm] = ce
    arrays = {arm: torch.stack([results[seed, arm] for seed in SEEDS]) for arm in ARMS}
    delta = arrays["nextlat"] - arrays["ntp"]
    return dict(
        stream=train_id,
        holdout=heldout,
        after_verb={arm: float(x[:, mask].double().mean()) for arm, x in arrays.items()},
        nextlat_minus_ntp=dict(
            all_tokens=paired_delta(delta, torch.ones_like(mask)), after_verb=paired_delta(delta, mask)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    metrics = compare(args.out, load(args.tokenizer), args.cache)
    with (args.out / "paired_language.json").open("x") as f:
        json.dump(metrics, f, allow_nan=False)
    print(metrics)
