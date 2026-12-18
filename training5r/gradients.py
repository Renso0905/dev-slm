"""Repeat synthetic backpropagation without any update. Compare isolation and deterministic execution."""

import argparse
import json
import os
from pathlib import Path

import torch

from curriculum5q.allocation import check
from dev_slm.eval.generalization import tensor_digest
from dev_slm.train import development_runtime as rt
from tools.experience5l.catalog import inputs as tokenizer

from .fixtures import inputs
from .kernel import accumulate


def run(ck, tok, out, strict):
    check(
        not strict or os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "Use an isolated process with cuBLAS config",
    )
    torch.use_deterministic_algorithms(strict)
    if strict:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model, opt, _, _ = rt.setup(ck, "cuda")
    batches = inputs(tokenizer(tok), 4, 2)
    runs = []
    result = dict(strict=strict, optimizer_steps=0, width=4, loops=8, runs=runs)
    for i in range(2):
        torch.manual_seed(1701)
        torch.cuda.reset_peak_memory_stats()
        try:
            metrics = accumulate(model, batches, 8, backward=True)
        except RuntimeError as exc:
            if not strict or "determin" not in str(exc).lower():
                raise
            result.update(blocked=str(exc)[:450])
            break
        gradients = {k: p.grad.detach().cpu().clone() for k, p in model.named_parameters() if p.grad is not None}
        runs.append(
            dict(
                loss=metrics["loss"],
                norm=metrics["gradient_norm"],
                digest=tensor_digest(gradients),
                peak=torch.cuda.max_memory_allocated(),
                seconds=metrics["seconds"],
            )
        )
        print(runs[-1], flush=True)
        if not i:
            first = gradients
        else:
            check(first.keys() == gradients.keys(), "Missing gradients")
            differences = {
                k: float((first[k] - v).abs().max()) for k, v in gradients.items() if not torch.equal(first[k], v)
            }
            result.update(
                changed=len(differences),
                largest=sorted(differences.items(), key=lambda pair: -pair[1])[:5],
                exact=not differences,
                parameters=len(first),
            )
    check(rt._fingerprint(model) == rt.TENSORS and not opt.muon.state and not opt.adamw.state, "Optimizer history")
    with out.open("x") as f:
        json.dump(result, f, sort_keys=True)
    print(result.get("blocked", result.get("largest")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ck", "tok", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--strict", action="store_true")
    run(**vars(p.parse_args()))
