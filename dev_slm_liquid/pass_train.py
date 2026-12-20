"""Matched Core-only and variable-depth language training on the frozen v4.9 starts (#60)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint, tensor_digest
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS, count
from .efficiency import optimizer, vocabulary_loss
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .study_efficiency import ROWS, parent
from .supplied import load
from .v5_train import BATCH, LR, STEPS, budget, data

ARMS = {"control": (False, False), "protect": (True, False), "variable": (False, True), "both": (True, True)}
PHASES = ("screen", "confirm")
CONTROLS = {"exit_gate", "loop_embedding", "w_depth_q", "loop_norm.weight", "depth_norm.weight"}


def editable(key):
    return key.startswith("core.") or key in CONTROLS


def restrict(model, protect):
    for key, p in model.named_parameters():
        p.requires_grad_(not protect or editable(key))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def signatures(model):
    state = model.state_dict()
    return {
        group: tensor_digest({k: v for k, v in state.items() if editable(k) == inside})
        for group, inside in (("core", True), ("outside", False))
    }


def schedule(variable):
    return (2, 4, 2, 8) * (STEPS // 4) if variable else (4,) * STEPS


@torch.inference_mode()
def evaluate(model, test, loops):
    if model.training or test.shape != (HOLDOUT, WIDTH + 1):
        raise ValueError("Expected held-out windows and frozen weights")
    scores = []
    for batch in test.split(BATCH):
        hidden, _, ran = model.forward_hidden(batch[:, :-1], num_loops=loops)
        if ran != loops:
            raise ValueError("Unexpected evaluation depth")
        scores.append(vocabulary_loss(model, hidden, batch[:, 1:], 0))
    return torch.stack(scores).mean().item()


def train(model, rows, arm, snapshot=None):
    if rows.shape != (ROWS, WIDTH + 1) or not rows.is_cuda:
        raise ValueError("Wrong stream or device")
    protect, variable = ARMS[arm]
    torch.manual_seed(model.seed + 101)
    sizes = budget(model, None)
    before = signatures(model)
    active = restrict(model, protect)
    opt = optimizer(model, LR, columns=True, scope="outer")
    wsd = WSDSchedule(STEPS, STEPS // 20, STEPS // 5)
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trace = []
    for i, (depth, batch) in enumerate(zip(schedule(variable), rows.split(BATCH), strict=True)):
        opt.set_lr_multiplier(wsd.lr_multiplier(i))
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=depth)
            loss = vocabulary_loss(model, h, batch[:, 1:], 1024)
        trace.append(ran)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            if not protect:
                model.clamp_null_mem_bias()
            if snapshot is not None:
                snapshot(i + 1, model)
        del h, loss
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    opt.zero_grad()
    model.eval()
    after = signatures(model)
    if (after["outside"] == before["outside"]) != protect or after["core"] == before["core"]:
        raise ValueError("Incorrect parameter scope")
    if tuple(trace) != schedule(variable) or sum(trace) != 4 * STEPS:
        raise ValueError("Unmatched depth budget")
    return dict(
        before=before,
        after=after,
        active=active,
        entries=sizes["total"],
        depths=trace,
        seconds=round(elapsed, 5),
        peak_bytes=peak,
    )


def folder(base, phase, seed):
    return base / phase / str(seed)


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


def restore(root, here, seed, arm):
    model, initial = parent(root, seed)
    record = json.loads((here / f"{arm}.json").read_text())
    if (record["seed"], record["arm"], record["initial"]) != (seed, arm, initial):
        raise ValueError("Wrong checkpoint")
    if arm != "frozen":
        weights = torch.load(here / f"{arm}.pt", map_location="cpu", weights_only=True)
        if weights.keys() != dict(model.named_parameters()).keys():
            raise ValueError("Wrong weights")
        model.load_state_dict({**model.state_dict(), **weights}, strict=True)
    if _fingerprint(model) != record["fingerprint"] or signatures(model) != record["after"]:
        raise ValueError("Snapshot changed")
    return model.eval()


def run(root, here, seed, phase, arm, rows, test):
    here.mkdir(exist_ok=True, parents=True)
    model, initial = parent(root, seed)
    entries = count(model)
    model.cuda()
    if arm == "frozen":
        timing = dict(entries=entries, after=signatures(model))
    else:
        timing = train(model, rows, arm)
    nll = {d: evaluate(model, test, d) for d in (4, 8)}
    model.cpu()
    record = dict(
        seed=seed,
        arm=arm,
        phase=phase,
        initial=initial,
        fingerprint=_fingerprint(model),
        stream=digest(rows.cpu()),
        held=digest(test.cpu()),
        nll=nll,
        **timing,
    )
    if arm != "frozen":
        with (here / f"{arm}.pt").open("xb") as f:
            torch.save({k: p.detach() for k, p in model.named_parameters()}, f)
    save(here / f"{arm}.json", record)
    restore(root, here, seed, arm)
    print(phase, seed, arm, nll, timing.get("seconds"), timing.get("active"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "base"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    tok = load(args.tokenizer)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for j, phase in enumerate(PHASES):
        rows, test = (x.cuda() for x in data(tok, args.cache, phase))
        for seed in SEEDS:
            arms = list(ARMS)
            if (seed + j) % 2 == 0:
                arms.reverse()
            for arm in ("frozen", *arms):
                run(args.root, folder(args.base, phase, seed), seed, phase, arm, rows, test)
