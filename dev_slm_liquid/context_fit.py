"""Matched Core-only continuations from the two verified wheel checkpoints (#60)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS
from .context_play import BATCH, STEPS, WIDTH, plays
from .efficiency import vocabulary_loss
from .nextlat_v49 import digest
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .wheel_eval import adapted
from .wheel_train import LR, isolate, outside
from .wheels import LOOPS

# (wheel practice condition, conditional practice condition)
ARMS = {"transfer": ("shared", "coherent"), "null": ("shared", "null"), "cold": ("independent", "coherent")}


def start(root, wheels, seed, arm):
    initial, fp = parent(root, seed)
    key = "base_" + ARMS[arm][0]
    pin = json.loads(Path("reports/bi_liquid_wheels.json").read_text())["seeds"][str(seed)]["arms"][key]["fit"]
    model = adapted(initial, wheels / f"{seed}.{key}.pt")
    if pin["initial"] != fp or _fingerprint(model) != pin["fingerprint"] or outside(model) != pin["outside"]:
        raise ValueError("Incorrect wheel checkpoint")
    return model, pin["fingerprint"]


def restore(root, wheels, out, seed, arm):
    model, fp = start(root, wheels, seed, arm)
    info = json.loads((out / f"{seed}.{arm}.json").read_text())
    model.core.load_state_dict(torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True))
    if (info["seed"], info["arm"], info["start"], info["fingerprint"], info["outside"]) != (
        seed,
        arm,
        fp,
        _fingerprint(model),
        outside(model),
    ):
        raise ValueError("Wrong continuation")
    return model, info


def fit(model, rows, *, steps=STEPS, midpoint=None, trainable=None, step_depth=None, schedule_steps=None):
    if not rows.is_cuda or rows.shape != (steps, BATCH, WIDTH):
        raise ValueError("Expected the matched CUDA stream")
    model.train()
    params = list(model.core.parameters() if trainable is None else trainable)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    # A prefix replay keeps the original decay boundary even when stopping early.
    wsd = training_schedule(steps, schedule_steps)
    losses = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_time = perf_counter()
    for step, batch in enumerate(rows):
        opt.param_groups[0]["lr"] = LR * wsd.lr_multiplier(step)
        opt.zero_grad(set_to_none=True)
        depth = LOOPS if step_depth is None else step_depth(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=depth)
            loss = vocabulary_loss(model, h, batch[:, 1:], 0)
        if ran != depth:
            raise ValueError("Depth drift")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if midpoint is not None and step + 1 == steps // 2:
            midpoint()
        if (step + 1) % 192 == 0:
            print(step + 1, round(torch.stack(losses[-64:]).mean().item(), 5), flush=True)
    torch.cuda.synchronize()
    seconds = perf_counter() - start_time
    peak = torch.cuda.max_memory_allocated()
    opt.zero_grad(set_to_none=True)
    model.eval()
    return dict(
        seconds=round(seconds, 4),
        peak_bytes=peak,
        loss_by_64=[round(v, 5) for v in torch.stack(losses).view(-1, 64).mean(1).tolist()],
    )


def training_schedule(steps, schedule_steps=None):
    horizon = steps if schedule_steps is None else schedule_steps
    if horizon < steps:
        raise ValueError("Schedule ends before the training stream")
    return WSDSchedule(horizon, 24, 96)


def run(tok, root, wheels, out, seed, arm):
    rows = plays(tok, seed)[ARMS[arm][1]]
    train, calibrate = rows[:STEPS], rows[STEPS:]
    model, fp = start(root, wheels, seed, arm)
    frozen = outside(model)
    entries = isolate(model)
    print(seed, arm, entries, flush=True)
    torch.manual_seed(seed + 203)
    stats = fit(model.cuda(), train.cuda())
    model.cpu()
    if _fingerprint(model) == fp or outside(model) != frozen:
        raise ValueError("Incorrect update scope")
    info = dict(
        seed=seed,
        arm=arm,
        start=fp,
        fingerprint=_fingerprint(model),
        outside=frozen,
        entries=entries,
        stream=digest(train),
        calibration=digest(calibrate),
        **stats,
    )
    with (out / f"{seed}.{arm}.pt").open("xb") as f:
        torch.save(model.core.state_dict(), f)
    save(out / f"{seed}.{arm}.json", info)
    print(seed, arm, info["seconds"], flush=True)


def args(*, evaluate=False, arms=tuple(ARMS)):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "wheels", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=arms, default=arms)
    if evaluate:
        p.add_argument("--cache", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    a = args()
    tok = load(a.tokenizer)
    a.out.mkdir(parents=True, exist_ok=True)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for j, s in enumerate(a.seeds):
        for name in a.arms[j:] + a.arms[:j]:
            run(tok, a.root, a.wheels, a.out, s, name)
