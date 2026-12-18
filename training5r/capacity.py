"""Disposable synthetic-only capacity experiment. Each invocation requires fresh owner permission."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import torch

from curriculum5q.allocation import check
from dev_slm.data.development_sources import sha
from dev_slm.eval.generalization import tensor_digest
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import Pilot, initial
from dev_slm.train.numerics import check_groups, expected_slots, optimizer_slots, validate
from dev_slm.train.scenarios import advance_plan
from tools.experience5l.catalog import inputs as tokenizer

from .checkpoint import resume, save
from .fixtures import inputs
from .kernel import accumulate


def moments(opt):
    return {
        f"{branch}/{idx}/{name}": value.detach().cpu().clone()
        for branch, part in opt.state_dict().items()
        for idx, record in part["state"].items()
        for name, value in record.items()
        if torch.is_tensor(value)
    }


def compare(left, right):
    check(left.keys() == right.keys(), "Keys differ")
    return dict(
        exact=tensor_digest(left) == tensor_digest(right),
        max_abs=max(float((left[k].float() - right[k].float()).abs().max()) for k in left),
        within_tolerance=all(torch.allclose(left[k], right[k], atol=1e-6, rtol=1e-5) for k in left),
    )


def attempt(runtime, tok, previous, width, ordinal, folder):
    model, opt, ema, schedule = runtime
    u = previous["update"] + 1
    check((width, u) == ((8, 1), (4, 2), (4, 2), (8, 3))[ordinal - 1] and 1 <= ordinal <= 4, "Step budget")
    check(
        rt._fingerprint(model) == previous["weights"] and optimizer_slots(opt.state_dict()) == previous["slots"],
        "Uncommitted state",
    )
    batches = inputs(tok, width, u)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
    check_groups(runtime, u, opt.state_dict(), live=True)
    stats = accumulate(model, batches, 8, backward=True)
    expected = expected_slots(opt, previous["slots"])
    check(all(any(k.startswith(branch + "/") for k in expected) for branch in ("muon", "adamw")), "Missing branch")
    # Reserve before calling either optimizer. No retries or continuation from a previous process.
    (folder / f"attempt-{ordinal}").touch(exist_ok=False)
    print("reserved synthetic step", ordinal, flush=True)
    opt.step()
    model.clamp_null_mem_bias()
    ema.update(model, step=u - 1)
    opt.zero_grad()
    validate(runtime, u)
    weights = rt._fingerprint(model)
    slots = optimizer_slots(opt.state_dict())
    check(slots == expected and weights != previous["weights"], "Optimizer did not advance as expected")
    torch.cuda.synchronize()
    stats.update(
        elapsed=perf_counter() - start,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        after_free=torch.cuda.mem_get_info()[0],
        lr=opt.base_lr * schedule.lr_multiplier(u - 1),
        update=u,
        weights=weights,
        slots=len(slots),
        ordinal=ordinal,
        hits=sum(b.stats["hits"] for b in batches),
        positives=sum(b.stats["positives"] for b in batches),
    )
    buffers = moments(opt)
    stats["moment_digest"] = tensor_digest(buffers)
    stats["moment_bytes"] = sum(v.numel() * v.element_size() for v in buffers.values())
    (folder / f"step-{ordinal}.json").write_text(json.dumps(stats, sort_keys=True))
    print("completed", ordinal, stats["elapsed"], stats["peak"], flush=True)
    return dict(update=u, weights=weights, slots=slots, moments=stats["moment_digest"]), stats


def run(ck, tok, folder, *, strict):
    if strict:
        check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Configure cuBLAS before startup")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    check(torch.are_deterministic_algorithms_enabled() == strict, "Unexpected runtime mode")
    folder.mkdir(parents=True, exist_ok=False)
    check(torch.cuda.is_bf16_supported(), "BF16 required")
    torch.manual_seed(1701)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    contract = dict(
        kind="synthetic_gpu", phase6="hold", training_authorized=False, pilot=Pilot().identity, initial=rt.INITIAL
    )
    runtime = rt.setup(ck, "cuda")
    stats = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        telemetry.start(root, "simulation")
        state = initial()
        start = dict(update=0, weights=rt.TENSORS, slots={})
        counters, row = attempt(runtime, tok, start, 8, 1, folder)
        stats.append(row)
        advance_plan(state, "none")
        telemetry.commit(root, state, "simulation", dict(physical=32768, synthetic=True, **{"optimizer": row}))
        t = perf_counter()
        pin = save(root, runtime, state, counters, contract)
        write_seconds = perf_counter() - t
        storage = (root / (pin + ".pt")).stat().st_size
        uninterrupted, row = attempt(runtime, tok, counters, 4, 2, folder)
        stats.append(row)
        actual = {k: v.detach().cpu().clone() for k, v in runtime[0].state_dict().items()}
        buffers = moments(runtime[1])
        del runtime
        torch.cuda.empty_cache()
        runtime = rt.setup(ck, "cuda")

        def verify(s, c):
            check(s == state and c == counters, "Checkpoint counters")

        t = perf_counter()
        _, recovered = resume(root, runtime, contract, pin, verify)
        restore_seconds = perf_counter() - t
        check(tensor_digest(moments(runtime[1])) == counters["moments"], "Lost moments")
        replayed, row = attempt(runtime, tok, recovered, 4, 3, folder)
        stats.append(row)
        check(uninterrupted["slots"] == replayed["slots"], "Slot replay drift")
        diff = dict(
            weights=compare(actual, {k: v.cpu() for k, v in runtime[0].state_dict().items()}),
            optimizer=compare(buffers, moments(runtime[1])),
            loss_abs=abs(stats[1]["loss"] - stats[2]["loss"]),
        )
        if not strict:
            _, row = attempt(runtime, tok, replayed, 8, 4, folder)
            stats.append(row)
    check(sha(ck) == rt.INITIAL, "Initialization changed")
    result = dict(
        contract=contract,
        strict=strict,
        device=torch.cuda.get_device_name(),
        total=total,
        free_before=free,
        steps=stats,
        allocation_headroom=free - max(r["reserved"] for r in stats),
        replay=diff,
        model_steps=0,
        synthetic_steps=len(stats),
        checkpoint_bytes=storage,
        write_seconds=write_seconds,
        restore_seconds=restore_seconds,
        partition=runtime[1].param_counts,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    (folder / "capacity.json").write_text(json.dumps(result, sort_keys=True, indent=2))
    print(diff, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "tokenizer", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--disposable-synthetic-only", action="store_true", required=True)
    p.add_argument("--mode", choices=("strict-three", "default-four"), required=True)
    args = p.parse_args()
    run(args.checkpoint, tokenizer(args.tokenizer), args.folder, strict=args.mode == "strict-three")
