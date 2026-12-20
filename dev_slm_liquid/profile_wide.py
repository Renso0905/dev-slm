"""Disposable fixed-input RTX 3080 timing comparison. No dataset or model export (#62)."""

import argparse
import gc
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch

from .efficiency import optimizer, vocabulary_loss
from .wide import LAYOUTS, WideBACA


def trial(name, batch, steps, seed=1701):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    inputs = torch.randint(16, 8192, (batch, 65), device="cuda")
    events = torch.randint(16, 8192, (batch, 4), device="cuda")
    records = torch.randint(16, 8192, (batch, 6, 16), device="cuda")
    model = WideBACA(LAYOUTS[name]).cuda().train()
    opt = optimizer(model, 1e-4, columns=True)

    def update():
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(inputs[:, :-1], observations=events, records=records)
            loss = vocabulary_loss(model, h, inputs[:, 1:])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return loss.detach(), norm.detach()

    for _ in range(3):
        update()
    if any(p.grad is None for p in model.parameters()):
        raise ValueError("Inactive parameters in the evidence path")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for _ in range(steps):
        start = perf_counter()
        loss, norm = update()
        torch.cuda.synchronize()
        elapsed.append(perf_counter() - start)
    seconds = statistics.median(elapsed)
    return dict(
        layout=name,
        parameters=sum(p.numel() for p in model.parameters()),
        core=sum(p.numel() for p in model.core.parameters()),
        batch=batch,
        steps=steps,
        median_ms=round(1000 * seconds, 3),
        targets_per_second=round(batch * 64 / seconds),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        last_synthetic_loss=float(loss),
        last_grad_norm=float(norm),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.report.exists():
        parser.error("Expected positive sizes and a fresh output")
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seed=1701,
        width=64,
        passes=4,
        events=4,
        records=[6, 16],
        warmup=3,
        trials=[],
    )
    for order in (list(LAYOUTS), list(reversed(LAYOUTS))):
        for name in order:
            result = trial(name, args.batch, args.steps)
            print(result, flush=True)
            report["trials"].append(result)
    with args.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
