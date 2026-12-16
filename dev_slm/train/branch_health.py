"""Is the M11 pairwise branch doing anything? A cheap no-grad probe for training logs."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from dev_slm.model import RecursiveSLM


@contextmanager
def _trace(branch):
    outputs: list[torch.Tensor] = []
    gates: list[torch.Tensor] = []
    handles = [branch.register_forward_hook(lambda _m, _i, out: outputs.append(out.detach().float()))]
    if branch.mode != "dense":
        handles.append(branch.gate.register_forward_hook(lambda _m, _i, out: gates.append(out.detach().float())))
    try:
        yield outputs, gates
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def branch_health(model: RecursiveSLM, input_ids: torch.Tensor, *, loops: int = 8) -> dict[str, object] | None:
    """Residual RMS the branch adds on each core pass, and how much its gates vary.

    No memory tokens and no early exit, so every probe sees the same `loops` passes. Returns None
    for a model without the branch. Gate statistics are left out for the plain-MLP control.
    """
    branch = model.core.scn
    if branch is None:
        return None
    was_training = model.training
    model.eval()
    try:
        with _trace(branch) as (outputs, gates):
            model.forward_hidden(input_ids, num_loops=loops)
    finally:
        model.train(was_training)
    if len(outputs) != loops:
        raise RuntimeError(f"Expected {loops} branch calls, saw {len(outputs)}")
    result: dict[str, object] = {
        "residual_rms": [round(float(o.square().mean().sqrt()), 6) for o in outputs],
        "out_weight_rms": round(float(branch.out.weight.detach().float().square().mean().sqrt()), 6),
    }
    if gates:
        probs = torch.stack([g.sigmoid().flatten(0, -2) for g in gates])  # passes x tokens x edges
        result.update(
            mean_gate=round(float(probs.mean()), 6),
            # Spread of each edge's gate across tokens, averaged over edges: 0 means a fixed gate.
            gate_token_std=round(float(probs.std(dim=1, correction=0).mean()), 6),
            # Spread of each edge's mean gate across passes: 0 means every pass gates alike.
            gate_pass_std=round(float(probs.mean(dim=1).std(dim=0, correction=0).mean()), 6),
            fraction_above_half=round(float((probs > 0.5).float().mean()), 6),
        )
    return result
