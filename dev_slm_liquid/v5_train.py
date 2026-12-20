"""v5.0–5.3 isolated language continuations. No inference-bundle writes (#60)."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.layers import checkpointed_mtp_ce_loss
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS, count
from .nextlat_v49 import HOLDOUT, WIDTH, digest, evaluate, losses, windows
from .study_efficiency import ROWS, parent
from .study_v4111 import filtered
from .supplied import LOOPS, load
from .v5_methods import RECIPES, Curriculum, DepthMixer, auxiliary_loss, make_optimizer

BATCH = 32
LR = 0.0004
STEPS = ROWS // BATCH
LIMIT = 3_000_000


def data(tok, cache, phase):
    if not cache.is_file() or phase not in ("screen", "confirm"):
        raise ValueError("Expected verified story cache and study phase")
    rows, test = windows(*filtered(None, cache), tok, ROWS * 2, HOLDOUT * 2, WIDTH)
    ref = json.loads(Path("reports/bi_liquid_efficiency.json").read_text())
    if digest(rows[:ROWS]) != ref["stream"] or digest(test[:HOLDOUT]) != ref["holdout"]:
        raise ValueError("Original story windows changed")
    i = int(phase == "confirm")
    return rows.split(ROWS)[i], test.split(HOLDOUT)[i]


def configure(model, recipe):
    count(model)
    if recipe.depth:
        # The extra branch must have the same starting weights independent of arm execution order.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model.seed + 202)
            model.depth_mixer = DepthMixer()
    return model


def budget(model, head):
    walk = model.cell.binding.walk
    tables = sum(b.numel() for part in (walk.stories, walk.predicates) for b in part.buffers())
    neural = sum(p.numel() for p in model.parameters())
    extra = sum(p.numel() for p in head.parameters()) if head is not None else 0
    if neural + tables + extra > LIMIT:
        raise ValueError("Exceeded 3M budget")
    return dict(neural=neural, tables=tables, auxiliary=extra, total=neural + tables + extra)


def train(model, rows, recipe):
    if rows.shape != (ROWS, WIDTH + 1):
        raise ValueError("Invalid token budget")
    device = model.embedder.emb.weight.device
    torch.manual_seed(model.seed + 101)
    head = None if recipe.auxiliary == "none" else nn.Linear(256, 64, bias=False).to(device)
    sizes = budget(model, head)
    opt = make_optimizer(model, recipe, LR)
    if head is not None:
        aux = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.1)
    schedule = WSDSchedule(STEPS, STEPS // 20, STEPS // 5)
    rows = rows.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    ref = plan = None
    if recipe.rho or recipe.order:
        model.eval()
        with torch.no_grad():
            ref = torch.cat([losses(model, x)[0] for x in rows.split(BATCH)])
        if recipe.order:
            plan = Curriculum(ref, BATCH)
        if device.type == "cuda":
            torch.cuda.synchronize()
    reference = perf_counter() - start if ref is not None else 0.0
    model.train()
    sequence = []
    indices = torch.arange(ROWS, device=device).split(BATCH)
    for step, idx in enumerate(indices):
        if plan:
            level, idx = plan.next(step)
        sequence.append(idx)
        batch = rows[idx]
        mult = schedule.lr_multiplier(step)
        opt.set_lr_multiplier(mult)
        opt.zero_grad()
        if head is not None:
            aux.param_groups[0]["lr"] = LR * mult
            aux.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)[0]
            loss, metrics = checkpointed_mtp_ce_loss(
                hidden,
                model.embedder,
                (),
                batch[:, 1:],
                chunk_tokens=1024,
                use_checkpoint=True,
                ntp_ref_nll=ref[idx] if recipe.rho else None,
            )
            if head is not None:
                loss = loss + 0.1 * auxiliary_loss(recipe.auxiliary, head, model.embedder, hidden, batch[:, 1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if head is not None:
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            aux.step()
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        if plan:
            plan.observe(level, metrics["loss"])
        del hidden, loss
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    seen = torch.cat(sequence).cpu()
    if not torch.equal(seen.sort().values, torch.arange(ROWS)):
        raise ValueError("Lost or repeated a story")
    opt.zero_grad()
    model.eval()
    return dict(
        seconds=round(elapsed, 4),
        reference_seconds=round(reference, 4),
        peak_bytes=peak,
        positions=ROWS * WIDTH,
        steps=STEPS,
        order=digest(seen),
        entries=sizes,
    )


def restore(root, folder, name, seed):
    model, initial = parent(root, seed)
    recipe = RECIPES[name]
    configure(model, recipe)
    meta = json.loads((folder / f"{name}.json").read_text())
    if (meta["seed"], meta["arm"], meta["recipe"], meta["initial"]) != (seed, name, asdict(recipe), initial):
        raise ValueError("Wrong source or arm")
    weights = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
    if weights.keys() != dict(model.named_parameters()).keys():
        raise ValueError("Unexpected parameter set")
    model.load_state_dict({**model.state_dict(), **weights}, strict=True)
    if _fingerprint(model) != meta["fingerprint"]:
        raise ValueError("Fingerprint mismatch")
    return model.eval()


def run(root, out, name, seed, phase, rows, test):
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / f"{name}.{ext}").exists() for ext in ("pt", "json")):
        raise FileExistsError("Use a fresh destination")
    model, initial = parent(root, seed)
    recipe = RECIPES[name]
    configure(model, recipe).cuda()
    timing = train(model, rows, recipe)
    held = evaluate(model, test)
    model.cpu()
    meta = dict(
        arm=name,
        seed=seed,
        depth_seed=seed + 202 if recipe.depth else None,
        phase=phase,
        recipe=asdict(recipe),
        initial=initial,
        fingerprint=_fingerprint(model),
        stream=digest(rows),
        holdout=digest(test),
        training=timing,
        held=held,
    )
    with (folder / f"{name}.pt").open("xb") as f:
        torch.save({k: v.detach() for k, v in model.named_parameters()}, f)
    with (folder / f"{name}.json").open("x") as f:
        json.dump(meta, f, allow_nan=False)
    restore(root, folder, name, seed)
    print(seed, name, round(held["nll"], 5), timing["seconds"], timing["peak_bytes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--phase", choices=("screen", "confirm"), default="screen")
    p.add_argument("--arms", nargs="+", choices=RECIPES, default=list(RECIPES))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    samples = data(load(args.tokenizer), args.cache, args.phase)
    print(torch.__version__, torch.cuda.get_device_name(), args.phase, *map(digest, samples), flush=True)
    for seed in args.seeds:
        for name in args.arms if seed % 2 else reversed(args.arms):
            run(args.root, args.out, name, seed, args.phase, *samples)
