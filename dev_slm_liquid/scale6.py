"""Paired from-scratch study of the original Unified BACA at 2M and 6M (#60)."""

import argparse
from copy import copy
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.batcher import pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS
from .context_play import BATCH, WIDTH
from .contexts import Event
from .efficiency import vocabulary_loss
from .model import scratch
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .scan import Row
from .supplied import TOKENIZER, load
from .v6_train import UPDATES, stories, streams
from .wheels import LOOPS

SIZES = {"2M": 1_992_584, "6M": 5_997_801}
INTERVAL = 16
PAST = 20
PREFIX = 5
TARGETS = BATCH * ((UPDATES - UPDATES // INTERVAL) * (WIDTH - 1) + (UPDATES // INTERVAL) * (WIDTH - PAST - PREFIX))
SCHEMA = "unified-baca-scale-1"


def build(size, seed):
    model = scratch(size=size, seed=seed, gain=0.125)
    require(model.counts()["inference_total"] == SIZES[size], "Unexpected inference budget")
    return model


def components(model):
    totals = {}
    retained = {id(p) for p in model.inference_parameters()}
    for name, p in model.named_parameters():
        if id(p) in retained:
            key = name.split(".")[0]
            totals[key] = totals.get(key, 0) + p.numel()
    require(sum(totals.values()) == model.counts()["inference_total"], "Tied weights counted twice")
    return totals


def history(past, device):
    """Only the earlier two ten-token observations are available to the reader."""
    require(past.ndim == 2 and past.size(1) == PAST and past.device.type == "cpu", "Expected a CPU prefix")
    store = TokenIdEpisodicStore(max_episodes=2 * len(past))
    ids = [[[store.add_episode("", page) for page in row]] for row in past.reshape(len(past), 2, PAST // 2).tolist()]
    memory = pack_chunk_episodes(store, ids, chunk_size=WIDTH - PAST - 1, k_mem=PAST)
    require(int(memory.chunk_tok_valid.sum()) == past.numel(), "Dropped past observations")
    return memory.to(device)


def memory_loss(model, batch, past, *, split="train"):
    require(batch.ndim == 2 and batch.size(1) == WIDTH, "Wrong memory batch")
    x = batch[:, PAST:-1]
    y = batch[:, PAST + 1 :].clone()
    y[:, : PREFIX - 1] = -100
    events = (Event("start", 0, PREFIX), Event("next", PREFIX, 15))
    rows = tuple(Row(Scope(f"scale/{i}", split), events, PREFIX) for i in range(len(batch)))
    if model.training:
        require(split == "train", "Development split is read-only")
    # For evaluation compute the same conditional likelihood without updating anything.
    if split != "train":
        require(
            split == "development" and not model.training and not torch.is_grad_enabled(), "Expected frozen scoring"
        )
        x_pre = model.forward_prelude_hidden(x[:, :PREFIX])
        encoded = model.encode_episodic_memory(past, query_ctx=x_pre.mean(1))
        h = model.forward_hidden(x, rows=rows, encoded_mem=encoded, num_loops=LOOPS)[0]
        pointer = copy(model.pointer)
        pointer.rows = rows
        return -pointer.log_likelihood(h, y, encoded, model.embedder).sum() / (len(batch) * (WIDTH - PAST - PREFIX))
    loss, metrics = model.compute_loss(
        x, y, rows=rows, prefix_len=PREFIX, mem_batch=past, num_loops=LOOPS, checkpoint_loops=False
    )
    require(
        metrics["completed_events"] == 2 * len(batch)
        and metrics["ntp_valid_tokens"] == len(batch) * (WIDTH - PAST - PREFIX),
        "Dropped events or targets",
    )
    return loss


def metadata(model, size):
    require(model.size == size, "Wrong checkpoint size")
    return dict(
        schema=SCHEMA,
        size=size,
        seed=model.seed,
        tokenizer=TOKENIZER,
        config=asdict(model.cfg),
        gain=model.initial_gain,
        loops=LOOPS,
        components=components(model),
        counts=model.counts(),
        fingerprint=_fingerprint(model),
    )


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    model = build(meta["size"], meta["seed"])
    model.load_state_dict(saved["weights"], strict=True)
    require(metadata(model, meta["size"]) == meta, "Checkpoint drift")
    return model


def train(out, seed, size, raw):
    require(raw.shape == (UPDATES, BATCH, WIDTH), "Wrong training stream")
    name = f"{seed}.{size}"
    path = out / f"{name}.pt"
    require(not path.exists() and not (out / f"{name}.json").exists(), "Use a fresh output folder")
    model = build(size, seed)
    start = _fingerprint(model)
    print(name, model.counts()["inference_total"], digest(raw), flush=True)
    model.cuda().train()
    params = model.inference_parameters()
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01, fused=True)
    wsd = WSDSchedule(UPDATES, 24, 96)
    rows = raw.cuda()
    losses = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = perf_counter()
    for i, batch in enumerate(rows):
        opt.param_groups[0]["lr"] = 0.001 * wsd.lr_multiplier(i)
        opt.zero_grad(set_to_none=True)
        episodic = (i + 1) % INTERVAL == 0
        if episodic:
            memory = history(raw[i, :, :PAST], "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if episodic:
                loss = memory_loss(model, batch, memory)
            else:
                h, _, depth = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)
                require(depth == LOOPS, "Loop drift")
                loss = vocabulary_loss(model, h, batch[:, 1:], 0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        losses.append(loss.detach())
        if (i + 1) % 256 == 0:
            print(name, i + 1, round(torch.stack(losses[-64:]).mean().item(), 4), flush=True)
    torch.cuda.synchronize()
    seconds = round(perf_counter() - begin, 4)
    peak = torch.cuda.max_memory_allocated()
    opt.zero_grad(set_to_none=True)
    model.cpu().eval()
    meta = metadata(model, size)
    require(meta["fingerprint"] != start, "No training")
    with path.open("xb") as f:
        torch.save(dict(meta=meta, weights=model.state_dict()), f)
    require(_fingerprint(restore(path)) == meta["fingerprint"], "Reload drift")
    save(
        out / f"{name}.json",
        dict(
            **meta,
            start=start,
            stream=digest(raw),
            targets=TARGETS,
            seconds=seconds,
            peak_bytes=peak,
            loss_by_64=torch.stack(losses).view(-1, 64).mean(1).tolist(),
        ),
    )
    print(name, seconds, peak, flush=True)


def args(*, evaluate=False):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--sizes", nargs="+", choices=tuple(SIZES), default=tuple(SIZES))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    if evaluate:
        p.add_argument("--dest", type=Path, help="Collect all three evaluated pairs into a scorecard")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    return a


if __name__ == "__main__":
    a = args()
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    print(torch.__version__, torch.cuda.get_device_name(), TARGETS, flush=True)
    for seed in a.seeds:
        raw = streams(tok, seed, text)["mixed"]
        for size in a.sizes if seed % 2 else reversed(a.sizes):
            train(a.out, seed, size, raw)
