"""v5.6. Learn the cost of further recursion from next-token prediction alone (#60)."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint, tensor_digest
from dev_slm.model.cooperation import ReadState
from dev_slm.model.layers import allow_mask_to_additive
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS
from .efficiency import optimizer, vocabulary_loss
from .model import RoutingCache
from .nextlat_v49 import WIDTH, digest
from .pass_train import PHASES, evaluate, folder, restore, save, signatures
from .scan import EventCache
from .study_efficiency import ROWS, parent
from .supplied import load
from .v5_train import BATCH, LR, budget, data

ARMS = ("fixed7", "range")
DEPTHS = tuple(range(2, 13))
COST = 0.003


def depths(arm, seed):
    if arm not in ARMS:
        raise ValueError("Unknown training arm")
    schedule = [7] * 56
    if arm == "range":
        schedule = [*DEPTHS] * 5 + [7]
        Random(seed).shuffle(schedule)
    return schedule


def risk(logits, nll, cost=COST):
    """Expected terminal CE plus cost per additional pass. Force the last exit."""
    if logits.shape != nll[..., :-1].shape or nll.size(-1) != len(DEPTHS) or cost < 0:
        raise ValueError("Expected ten hazards, eleven losses and nonnegative cost")
    survival = F.pad((-logits).sigmoid().cumprod(-1), (1, 0), value=1)
    mass = survival * F.pad(logits.sigmoid(), (0, 1), value=1)
    return (mass * (nll.detach() + cost * torch.arange(len(DEPTHS), device=nll.device))).sum(-1).mean()


def policy():
    return nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 16), nn.SiLU(), nn.Linear(16, 1))


class Stop:
    """Median exit of the prompt's learned distribution. Never consult a plan or a target."""

    def __init__(self, head):
        self.head = head
        self.remaining = 1.0

    def __call__(self, depth, hidden):
        if len(hidden) != 1 or depth not in DEPTHS:
            raise ValueError("One request per adaptive cache")
        if depth == DEPTHS[-1]:
            return True
        self.remaining *= (-self.head(hidden[:, -1].float())).sigmoid().item()
        return self.remaining <= 0.5


@torch.no_grad()
def prefill(
    model,
    ids,
    *,
    stop_when,
    rows=(),
    encoded_mem=None,
    attention_allow_mask=None,
    pointer_features=False,
    use_cache=False,
    past_cache=None,
    adaptive_eps=None,
):
    """Research-only fresh prompt loop. Use the stock Unified decoder on the resulting cache."""
    if model.training or past_cache is not None or adaptive_eps is not None:
        raise ValueError("Expected a fresh evaluation prompt and a single policy")
    view = model._view(ids, rows)
    x = view.embedder.embed(ids)
    bias = allow_mask_to_additive(attention_allow_mask, dtype=x.dtype) if attention_allow_mask is not None else None
    opts = dict(attn_mask=bias, is_causal=bias is None, use_cache=use_cache)
    anchor, v0, pre_kv, pre_conv = view.prelude.forward_cached(x, view.rope, return_v0=True, **opts)
    h, state = anchor, ReadState()
    history, keys, convs = [], [], []
    window = view.cfg.loop_attn_res_window if view.cfg.use_loop_attn_res else 1
    for depth in range(1, DEPTHS[-1] + 1):
        h, kv, conv = view._core_loop_step_cached(
            h,
            anchor,
            v0,
            bias,
            loop_idx=depth - 1,
            enc_mem=encoded_mem,
            recent_states=history,
            read_state=state,
            use_cache=use_cache,
        )
        history = [*history, h][-window:]
        if use_cache:
            keys.append(kv)
            if conv is not None:
                convs.append(conv)
        if depth >= DEPTHS[0] and stop_when(depth, h):
            break
    out, _, last_kv, last_conv = view.coda.forward_cached(h, view.rope, **opts)
    h = view.final_norm(out)
    if pointer_features and view.pointer.last_read is not None:
        h = view.pointer.read_features(h, view.pointer.last_read)
    cache = None
    if use_cache:
        parts = dict(
            prelude_kv=pre_kv,
            core_kvs=keys,
            coda_kv=last_kv,
            num_loops=depth,
            prelude_conv=pre_conv,
            core_convs=convs or None,
            coda_conv=last_conv,
            routing_ids=ids.clone(),
        )
        cache = EventCache(**parts, cursors=view.prelude.cursors) if rows else RoutingCache(**parts)
    return h, cache, depth


@torch.no_grad()
def trace(model, batch):
    states, losses = [], []

    def observe(depth, h):
        out = model.coda.forward_cached(h, model.rope, is_causal=True)[0]
        logits = model.embedder.project_logits(model.final_norm(out)).float()
        losses.append(F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none"))
        if depth < DEPTHS[-1]:
            states.append(h.float())
        return False

    prefill(model, batch[:, :-1], stop_when=observe)
    return torch.stack(states, dim=2).flatten(0, 1), torch.stack(losses, dim=2).flatten(0, 1)


def train(model, rows, arm):
    if rows.shape != (ROWS, WIDTH + 1) or not rows.is_cuda:
        raise ValueError("Expected a complete CUDA story split")
    torch.manual_seed(model.seed + 101)
    head = policy().cuda()
    sizes = budget(model, head)
    schedule = depths(arm, model.seed)
    opt = optimizer(model, LR, columns=True, scope="outer")
    wsd = WSDSchedule(len(schedule), 3, 11)
    fit = torch.optim.AdamW(head.parameters(), lr=0.003)
    batches = rows.split(BATCH)
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for step, d in enumerate(schedule):
        batch = batches[step]
        opt.set_lr_multiplier(wsd.lr_multiplier(step))
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=d)
            loss = vocabulary_loss(model, h, batch[:, 1:], 1024)
        if ran != d:
            raise ValueError("Wrong training depth")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
    opt.zero_grad()
    model.eval()
    # Reserve eight disjoint batches for policy fitting. One update per group of 128 positions.
    for batch in batches[len(schedule) :]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states, costs = trace(model, batch)
        for x, y in zip(states.split(128), costs.split(128), strict=True):
            fit.zero_grad(set_to_none=True)
            risk(head(x).squeeze(-1), y).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            fit.step()
    torch.cuda.synchronize()
    return head.eval(), dict(
        sizes=sizes,
        seconds=round(perf_counter() - start, 4),
        peak_bytes=torch.cuda.max_memory_allocated(),
        schedule=schedule,
        policy_batches=len(batches) - len(schedule),
        cost=COST,
    )


def read(root, here, seed, arm):
    model = restore(root, here, seed, arm)
    info = json.loads((here / f"{arm}.json").read_text())
    head = policy()
    head.load_state_dict(torch.load(here / f"{arm}.stop.pt", weights_only=True, map_location="cpu"))
    if tensor_digest(head.state_dict()) != info["policy"] or info["schedule"] != depths(arm, seed):
        raise ValueError("Wrong halting policy or schedule")
    return model, head.eval(), info


def run(root, here, seed, phase, arm, rows, test):
    here.mkdir(exist_ok=True, parents=True)
    model, initial = parent(root, seed)
    head, info = train(model.cuda(), rows, arm)
    nll = {d: evaluate(model, test, d) for d in (4, 7, 12)}
    model.cpu()
    head.cpu()
    record = dict(
        seed=seed,
        arm=arm,
        phase=phase,
        initial=initial,
        after=signatures(model),
        fingerprint=_fingerprint(model),
        policy=tensor_digest(head.state_dict()),
        stream=digest(rows.cpu()),
        held=digest(test.cpu()),
        nll=nll,
        **info,
    )
    for suffix, weights in (("", dict(model.named_parameters())), (".stop", head.state_dict())):
        with (here / f"{arm}{suffix}.pt").open("xb") as f:
            torch.save({k: v.detach() for k, v in weights.items()}, f)
    save(here / f"{arm}.json", record)
    read(root, here, seed, arm)
    print(phase, seed, arm, nll, info["seconds"], flush=True)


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
            for arm in ARMS if (seed + j) % 2 else reversed(ARMS):
                run(args.root, folder(args.base, phase, seed), seed, phase, arm, rows, test)
