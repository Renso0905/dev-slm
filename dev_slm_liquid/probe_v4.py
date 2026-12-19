"""Frozen v4 analysis. Separate evidence state changes from answer changes."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v4 import restore
from .model import scratch
from .supplied import inputs, load, target
from .supplied_eval import cases, generate


@torch.inference_mode()
def probe(model, tok, count):
    if model.training or count <= 0:
        raise ValueError("Expected frozen model and positive world count")
    before = _fingerprint(model)
    device = model.embedder.logit_gain.device
    base, swapped = cases("base", count), cases("binding", count)

    def matrices(rows):
        out = []
        for start in range(0, count, 24):
            _, batch, _ = inputs(tok, rows[start : start + 24], device)
            out.append(model.encode_episodic_memory(batch).evidence.matrix.cpu())
        return torch.cat(out)

    original = matrices(base)
    change = (original - matrices(swapped)).flatten(1).norm(dim=-1)
    ranks = torch.linalg.matrix_rank(original)

    def guesses(reader, rows):
        return [v for start in range(0, count, 24) for v in generate(reader, tok, rows[start : start + 24])]

    expected = [target(tok, e.answer)[0] for e in base]
    changed = [target(tok, e.answer)[0] for e in swapped]
    controls = {}
    for name in ("full", "bridge", "reverse", "support"):
        if name == "full":
            reader = model
        else:
            design = replace(model.design, **{name: False})
            reader = scratch(seed=model.seed, gain=model.initial_gain, design=design).to(device)
            reader.load_state_dict(model.state_dict(), strict=True)
        pred, alt = guesses(reader, base), guesses(reader, swapped)
        controls[name if name == "full" else "without_" + name] = dict(
            original_correct=sum(a == b for a, b in zip(pred, expected, strict=True)),
            answer_changes=sum(a != b for a, b in zip(pred, alt, strict=True)),
            both_correct=sum(a == b and c == d for a, b, c, d in zip(pred, expected, alt, changed, strict=True)),
        )
    if _fingerprint(model) != before:
        raise RuntimeError("Evaluation changed the model")
    return dict(
        fingerprint=before,
        worlds=count,
        device=str(device),
        matrix_rank_min=int(ranks.min()),
        matrix_rank_max=int(ranks.max()),
        matrix_changes=int((change > 1e-5).sum()),
        mean_change_norm=float(change.mean()),
        controls=controls,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--worlds", type=int, default=120)
    args = p.parse_args()
    model, _ = restore(args.folder, "V4", args.device)
    report = probe(model, load(args.tokenizer), args.worlds)
    with (args.folder / "binding_probe.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report)
