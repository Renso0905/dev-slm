"""Fit only the recurrent block on forward play transcripts, without any probe data."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint, tensor_digest
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS, count
from .efficiency import vocabulary_loss
from .nextlat_v49 import digest
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_train import LIMIT
from .wheels import BATCH, BEATS, LOOPS, STEPS, stream

LR = 0.001


def outside(model):
    return tensor_digest({k: v for k, v in model.state_dict().items() if not k.startswith("core.")})


def isolate(model):
    model.requires_grad_(False)
    model.core.requires_grad_(True)
    active = sum(p.numel() for p in model.core.parameters())
    # Reserve an exact starting block for memory sessions. No compressed approximation.
    total = count(model) + active
    if total > LIMIT:
        raise ValueError("Core plus protected starting block exceeds 3M")
    return total


def train(model, rows, *, steps=STEPS):
    if rows.shape != (steps, BATCH, 4 * BEATS) or not rows.is_cuda:
        raise ValueError("Expected the complete CUDA stream")
    model.train()
    opt = torch.optim.AdamW(model.core.parameters(), lr=LR, weight_decay=0.01, fused=True)
    wsd = WSDSchedule(steps, 24, 96)
    trace = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()
    for step, batch in enumerate(rows):
        opt.param_groups[0]["lr"] = LR * wsd.lr_multiplier(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)
            loss = vocabulary_loss(model, h, batch[:, 1:], 0)
        if ran != LOOPS:
            raise ValueError("Depth drift")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.core.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append(loss.detach())
        if (step + 1) % 128 == 0:
            print(step + 1, round(torch.stack(trace[-32:]).mean().item(), 4), flush=True)
    torch.cuda.synchronize()
    elapsed = perf_counter() - tick
    opt.zero_grad(set_to_none=True)
    model.eval()
    return dict(
        seconds=round(elapsed, 3),
        peak_bytes=torch.cuda.max_memory_allocated(),
        loss_by_64=[round(x, 5) for x in torch.stack(trace).view(-1, 64).mean(1).tolist()],
    )


def check_reader(out, seed, fp, extended):
    for key, n in (("reader", 6), ("audit", 3)) if extended else (("reader", 6),):
        gate = json.loads((out / f"{seed}.{key}.json").read_text())
        if (
            gate["initial"] != fp
            or len(gate["results"]) != n
            or any(p["zero_prompt"]["pairs"] != [] for p in gate["results"].values())
        ):
            raise ValueError("Missing or successful reader control")


def run(tok, root, out, seed, extended=False):
    streams = stream(tok, seed, extended)
    for arm in streams if seed % 2 else reversed(streams):
        model, fp = parent(root, seed)
        check_reader(out, seed, fp, extended)
        total = isolate(model)
        frozen = outside(model)
        torch.manual_seed(seed + 713)
        key = f"{seed}.base_{arm}" if extended else f"{seed}.{arm}"
        print(key, flush=True)
        timing = train(model.cuda(), streams[arm].cuda(), steps=len(streams[arm]))
        model.cpu()
        if outside(model) != frozen or _fingerprint(model) == fp:
            raise ValueError("Wrong update scope")
        record = dict(
            seed=seed,
            arm=arm,
            initial=fp,
            fingerprint=_fingerprint(model),
            outside=frozen,
            entries=total,
            stream=digest(streams[arm]),
            **timing,
        )
        with (out / f"{key}.pt").open("xb") as f:
            torch.save(model.core.state_dict(), f)
        save(out / f"{key}.json", record)
        print(seed, arm, timing, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    tok = load(a.tokenizer)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in SEEDS:
        run(tok, a.root, a.out, seed, a.extended)
