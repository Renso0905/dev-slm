"""One 32-window loss and telemetry path for held data and synthetic engineering runs."""

from math import isfinite
from time import perf_counter

import torch

from curriculum5q.allocation import check
from dev_slm.train.development import Pilot
from dev_slm.train.trainer import development_loss

SIGNALS = (
    "sequence_loss",
    "mtp",
    "deep_sup_loss",
    "jepa_loss",
    "infonce_loss",
    "working_gate",
    "steering",
    "branch_residual",
    "router_generate",
    "router_token",
    "router_span",
)


def accumulate(model, batches, loops, *, backward=False):
    """Match advance's mean over microbatches. Only marked fixture batches may request gradients here."""
    width = len(batches[0].batch.input_ids)
    check(
        width in (4, 8)
        and len(batches) * width == 32
        and all(len(b.batch.input_ids) == width and b.stats["physical"] == width * 1024 for b in batches),
        "Bad accumulation",
    )
    check(sum(width for b in batches if b.batch.mode == "prefix_lm") == 8, "Prefix drift")
    if backward and not all(b.stats["fixture"] for b in batches):
        raise PermissionError("The 5Q curriculum is held")
    model.core.unmerge_entry_lora()
    model.train(backward)
    model.zero_grad(set_to_none=True)
    start = perf_counter()
    metrics = []
    with torch.set_grad_enabled(backward):
        for b in batches:
            loss, m = development_loss(model, b, loops)
            if backward:
                (loss / len(batches)).backward()
            metrics.append(m)
            del loss
    result = dict(
        width=width,
        loops=loops,
        physical=32768,
        targets=sum(m["scored"][0] for m in metrics),
        loss=sum(m["loss"] for m in metrics) / len(metrics),
        eligible={},
    )
    for field in SIGNALS:
        pairs = [(m[field], m.get(field + "_n", 1)) for m in metrics if field in m]
        if pairs:
            n = sum(weight for _, weight in pairs)
            check(n > 0, "Empty metric")
            result[field] = sum(v * weight for v, weight in pairs) / n
            result["eligible"][field] = n
    if backward:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), Pilot().clip, error_if_nonfinite=True)
        post = float(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm())
        check(0 < post <= Pilot().clip + 1e-5, "Invalid clipped norm")
        result.update(gradient_norm=float(norm), clipped_norm=post)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    result["seconds"] = perf_counter() - start
    check(all(isfinite(v) for v in result.values() if isinstance(v, float)), "Invalid metric")
    return result
