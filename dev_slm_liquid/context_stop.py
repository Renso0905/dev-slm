"""Fit a small stopping policy to forward observations disjoint from Core adaptation."""

from collections import Counter

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import tensor_digest

from .autonomy import DEPTHS, policy, prefill, risk, trace
from .context_attention import LONG, make
from .context_fit import args
from .context_play import BATCH, CALIBRATE, STEPS, WIDTH, plays
from .context_probe import FAMILIES, cases, grade
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v5_train import LIMIT
from .wheel_eval import predict
from .wheel_pool import Alternative


@torch.no_grad()
def pool_passes(model, ids, observe):
    x = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    model.core(x, DEPTHS[-1], observe=observe)


@torch.no_grad()
def pool_trace(model, batch):
    states, losses = [], []

    def observe(depth, h):
        out = model.coda(h, model.rope, is_causal=True)[0]
        logits = model.embedder.project_logits(model.final_norm(out)).float()
        losses.append(F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none"))
        if depth < DEPTHS[-1]:
            states.append(h.float())
        return False

    pool_passes(model, batch[:, :-1], observe)
    return torch.stack(states, dim=2).flatten(0, 1), torch.stack(losses, dim=2).flatten(0, 1)


def fit_head(model, rows, seed=None):
    if model.training or rows.shape != (CALIBRATE, BATCH, WIDTH):
        raise ValueError("Frozen model and reserved calibration plays required")
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((model.seed if seed is None else seed) + 742)
        head = policy().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    for batch in rows.to(device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            states, losses = (pool_trace if isinstance(model, Alternative) else trace)(model, batch)
        for x, y in zip(states.split(128), losses.split(128), strict=True):
            opt.zero_grad(set_to_none=True)
            risk(head(x).squeeze(-1), y).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    head.eval().cpu()
    return head, tensor_digest(head.state_dict())


@torch.inference_mode()
def exits(model, head, ids):
    """Select each request's first median exit from its own previous states only."""
    if head.training or model.training:
        raise ValueError("Expected frozen policy and Core")
    remaining = torch.ones(len(ids), device=ids.device, dtype=torch.float64)
    selected = ids.new_full((len(ids),), DEPTHS[-1])

    def observe(depth, h):
        if depth == DEPTHS[-1]:
            return True
        remaining.mul_((-head(h[:, -1].float()).squeeze(-1)).sigmoid())
        selected.masked_fill_((selected == DEPTHS[-1]) & (remaining <= 0.5), depth)
        return bool((remaining <= 0.5).all())

    if isinstance(model, Alternative):
        pool_passes(model, ids, observe)
    else:
        prefill(model, ids, stop_when=observe)
    return selected


def replay(model, head, ids):
    # Batch requests by selected depth. This is a score replay, not a speed measurement.
    depths = exits(model, head, ids)
    words, ends = torch.empty_like(depths), torch.empty_like(depths)
    for d in depths.unique().tolist():
        mask = depths == d
        _, words[mask], ends[mask] = predict(model, ids[mask], d)
    return words, ends, dict(Counter(depths.tolist()))


def run(tok, root, wheels, out, seed, arm):
    model, entries, _ = make(root, wheels, seed, arm)
    model.core.load_state_dict(torch.load(out / f"{seed}.{arm}.pt", weights_only=True, map_location="cpu"))
    fp = tensor_digest(model.state_dict())
    if fp != read(out / f"{seed}.{arm}.json")["fingerprint"]:
        raise ValueError("Unexpected checkpoint")
    head, policy_fp = fit_head(model.cuda(), plays(tok, seed)["coherent"][STEPS:], seed)
    entries += sum(p.numel() for p in head.parameters())
    if entries > LIMIT:
        raise ValueError("Exceeded 3M with stopping")
    with (out / f"{seed}.{arm}.stop.pt").open("xb") as f:
        torch.save(head.state_dict(), f)
    head.cuda()
    split = "final" if arm in LONG else "audit"
    result = {}
    for family in FAMILIES:
        rows = cases(family, split)
        ids = torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda")
        words, last, hist = replay(model, head, ids)
        result[family] = dict(**grade(tok, rows, words, last), depths=hist)
    if tensor_digest(model.state_dict()) != fp:
        raise ValueError("Calibration changed the model")
    save(out / f"{seed}.{arm}.adaptive.json", dict(fingerprint=fp, entries=entries, policy=policy_fp, results=result))
    print(seed, arm, {k: v["complete"] for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    a = args(arms=("attention", "review", "long"))
    tok = load(a.tokenizer)
    for seed in a.seeds:
        for arm in a.arms:
            run(tok, a.root, a.wheels, a.out, seed, arm)
