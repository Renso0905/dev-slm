"""Synthetic optimizer and restart validation. No model or corpus input. No surviving weights."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage

from .model import V75
from .spec import Options, Spec
from .train import Trainer


def digest(tensors):
    h = hashlib.sha256()
    for p in tensors:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def validation(tok, spec=Spec(), device="cuda", sustained=100):
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    # A separate seed and random, independent token streams. Never open an export.
    trainer = Trainer(V75.scratch(spec).to(device), tokenizer=tok, boost=True)
    torch.manual_seed(75119)
    sep = 365 if tok else 99
    width = 512 if gpu else 12
    pages = tuple(
        Passage(str(i), (20 + i % 50, sep, 71, sep, 80 + i % 12), "synthetic", i) for i in range(96 if gpu else 4)
    )
    book = Book(pages)
    version = "v75-optimizer-only-" + book.version
    before = digest(trainer.model.parameters())
    free = []
    elapsed = []
    norms, losses = [], []

    def one(count=1):
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        tokens = torch.randint(16, spec.vocab, (count, width + 1), device=device)
        rows = [(z[:-1], z[1:], 2, book if i == 0 else Book()) for i, z in enumerate(tokens)]
        rows = [(x, y.clone(), cut, b) for x, y, cut, b in rows]
        for _, y, cut, _ in rows:
            y[:cut] = -100
        opts = Options(rounds=4 if gpu else 2, separator=sep, cursor=trainer.step, explore=True)
        value = trainer.microbatch(rows, opts)
        norm = trainer.update()
        if not math.isfinite(value + norm):
            raise RuntimeError("Nonfinite synthetic update")
        if gpu:
            torch.cuda.synchronize()
            free.append(torch.cuda.mem_get_info()[0] / 2**20)
        elapsed.append(time.perf_counter() - start)
        norms.append(norm)
        losses.append(value)
        return digest([tokens]), trainer.candidates, value

    warmup = 10 if gpu else 1
    for _ in range(warmup):
        one()
    if before == digest(trainer.model.parameters()) or not all(o.state for o in trainer.opts):
        raise RuntimeError("Optimizer state did not advance")
    if gpu:
        for n in (32, 32, 32, 4):
            one(n)
    timed = sum(elapsed[warmup:])
    with TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.pt"
        cursor = (trainer.step, trainer.positions, trainer.targets)
        trainer.save(path, version, cursor)
        first = one()
        params = digest(trainer.model.parameters())
        averages = digest(trainer.ema)
        del trainer
        trainer, restored = Trainer.load(path, version, device, tokenizer=tok)
        if cursor != restored or cursor != (trainer.step, trainer.positions, trainer.targets):
            raise RuntimeError("Runtime counters diverged")
        second = one()
        relative = abs(first[2] - second[2]) / max(abs(first[2]), 1e-9)
        if first[:2] != second[:2] or relative > 0.001:
            raise RuntimeError("Restart drift")
        equal = params == digest(trainer.model.parameters())
        ema = averages == digest(trainer.ema)
        if (not gpu or torch.are_deterministic_algorithms_enabled()) and not (equal and ema):
            raise RuntimeError("Deterministic replay diverged")
    for _ in range(sustained):
        one()
    if not all(torch.isfinite(p).all() for p in [*trainer.model.parameters(), *trainer.ema]):
        raise RuntimeError("Nonfinite weights")
    mib = min(free) if gpu else None
    return dict(
        device=torch.cuda.get_device_name() if gpu else "cpu",
        torch=str(torch.__version__),
        parameters=spec.count(),
        synthetic_seed=spec.seed,
        export_updates=0,
        positions_per_microstep=width,
        warmup=warmup,
        timed_microsteps=100 if gpu else 0,
        timed_seconds=timed,
        full_16384_position_updates=3 if gpu else 0,
        sustained_updates=sustained,
        sustained_positions_per_update=width,
        sustained_positions_per_second=sustained * width / sum(elapsed[-sustained:]),
        max_gradient_norm=max(norms),
        loss_range=[min(losses), max(losses)],
        finite=True,
        identical_ids_and_candidates=True,
        resumed_relative_error=relative,
        exact_next_parameters=equal,
        exact_next_ema=ema,
        minimum_sampled_free_MiB=mib,
        allocated_MiB=torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
        reserved_MiB=torch.cuda.max_memory_reserved() / 2**20 if gpu else None,
        sampled_headroom_ok=mib >= 1024 if gpu else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    result = validation(load(args.tokenizer), Spec(seed=75119))
    print(result)
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
