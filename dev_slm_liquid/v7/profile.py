"""Disposable CUDA engineering exercise. No corpus, persisted weights or benchmark."""

import argparse
import gc
import json
import math
import tempfile
import time
from pathlib import Path
from statistics import median

import torch

from .model import V7, Options
from .search import Book, Index, Passage
from .train import Trainer


def fixture(size):
    return (
        Book(tuple(Passage(str(i), tuple(range(20 + i, 20 + i + size // 4)), str(i), i + 1) for i in range(4)))
        if size
        else Book()
    )


def sample(trainer, book, length, rounds, cursor, acc, compare=False):
    rng = torch.Generator().manual_seed(81000 + cursor)
    ids = torch.randint(16, 8192, (length + 1,), generator=rng).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = trainer.model(ids[:-1], length // 2, book, Options(rounds))
        loss = trainer.model.loss(result, ids[1:])
    (loss / acc).backward()
    trainer.positions += length
    if compare:
        trace = [(r["terms"], r["retained"]) for r in result.trace]
        return loss.item(), trace, ids.cpu(), trainer.model.probabilities(result)[-1].detach().cpu()
    return loss.detach()


def resume_check(trainer, book, length, rounds, acc):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "recovery.pt"
        cursor = trainer.positions // length
        trainer.save(path, book.version, cursor)
        size = path.stat().st_size
        a = sample(trainer, book, length, rounds, cursor, acc, True)
        trainer.model.zero_grad(set_to_none=True)
        other, cursor = Trainer.load(path, book.version, "cuda")
        b = sample(other, book, length, rounds, cursor, acc, True)
        if not (
            a[1] == b[1]
            and torch.equal(a[2], b[2])
            and math.isclose(a[0], b[0], rel_tol=0.001)
            and torch.equal(a[3], b[3])
        ):
            raise RuntimeError(
                f"Resume mismatch: loss {a[0]} {b[0]}, trace {a[1] == b[1]}, batch {torch.equal(a[2], b[2])}, "
                f"max probability error {(a[3] - b[3]).abs().max().item()}"
            )
        return dict(bytes=size, next_loss=a[0], reload_loss=b[0], same_batch_trace_and_probabilities=True)


def profile(length, rounds, size, steps, acc, warmup, resume):
    from unittest.mock import patch

    fetch = Index.fetch
    timings = []

    def timed(index, terms, q):
        start = time.perf_counter()
        result = fetch(index, terms, q)
        timings.append((time.perf_counter() - start) * 1000)
        return result

    with patch.object(Index, "fetch", timed):
        data = _measure(length, rounds, size, steps, acc, warmup, resume)
    tail = (-steps) % acc + 2 if resume else 0
    if len(timings) != ((warmup + steps + tail) * min(rounds, 4) if size else 0):
        raise RuntimeError("Unexpected number of searches including recovery")
    measured = timings[warmup * min(rounds, 4) : (warmup + steps) * min(rounds, 4)]
    if size:
        if len(measured) != steps * min(rounds, 4):
            raise RuntimeError("Checkpoint replay triggered extra searches")
        data.update(
            searches=len(measured),
            fetch_p50_ms=median(measured),
            fetch_p95_ms=sorted(measured)[math.ceil(0.95 * len(measured)) - 1],
        )
    return data


def _measure(length, rounds, size, steps, acc, warmup, resume):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trainer = Trainer(V7.scratch().cuda())
    book = fixture(size)
    peak_free = torch.cuda.mem_get_info()[0]
    times = []
    for i in range(warmup + steps):
        if i == warmup:
            trainer.model.zero_grad(set_to_none=True)
            start = time.perf_counter()
        t = time.perf_counter()
        loss = sample(trainer, book, length, rounds, i, acc)
        index = i if i < warmup else i - warmup
        if (index + 1) % acc == 0:
            grad = trainer.update()
        torch.cuda.synchronize()
        peak_free = min(peak_free, torch.cuda.mem_get_info()[0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        if i >= warmup:
            times.append(time.perf_counter() - t)
            if (index + 1) % (10 * acc) == 0:
                print("updates", trainer.step, "tokens/s", round(length / median(times)), flush=True)
    elapsed = time.perf_counter() - start
    data = dict(
        length=length,
        rounds=rounds,
        evidence=size,
        accumulation=acc,
        warmup=warmup,
        microsteps=steps,
        updates=steps // acc,
        last_loss=loss.item(),
        last_gradient_norm=grad,
        positions_s=length * steps / elapsed,
        seconds=elapsed,
        p50_step_ms=median(times) * 1000,
        p95_step_ms=sorted(times)[math.ceil(0.95 * steps) - 1] * 1000,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        min_sampled_free_mib=peak_free / 2**20,
    )
    if resume:
        # Complete the final accumulation outside the timing window. Never serialize partial gradients.
        for j in range((-steps) % acc):
            sample(trainer, book, length, rounds, warmup + steps + j, acc)
        if steps % acc:
            trainer.update()
        data["updates_at_save"] = trainer.step
        data["recovery"] = resume_check(trainer, book, length, rounds, acc)
        data["peak_including_recovery_mib"] = torch.cuda.max_memory_allocated() / 2**20
        data["free_after_recovery_mib"] = torch.cuda.mem_get_info()[0] / 2**20
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", choices=["matrix", "max", "stress", "sustain"], default="matrix")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    results = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), runs=[])
    jobs = [
        (256, 2, 0, 1, 1, 0, True),
        (256, 2, 64, 1, 1, 0, True),
        (512, 4, 128, 100, 32, 10, False),
        (1024, 6, 256, 100, 16, 10, True),
    ]
    if args.probe == "max":
        jobs = jobs[-1:]
    elif args.probe == "stress":
        jobs = [(512, 4, 128, 100, 1, 10, True)]
    elif args.probe == "sustain":
        jobs = [(512, 4, 128, 3200, 32, 10, True)]
    for config in jobs:
        data = profile(*config)
        results["runs"].append(data)
        print(data, flush=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
