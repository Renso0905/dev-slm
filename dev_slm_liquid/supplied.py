"""Phase 1. Matched, from-scratch Prefix-LM runs with one supplied Fork B pool per example."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.batcher import pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import digest, seed
from dev_slm.train.optim import HybridMuonAdamW, WSDSchedule

from .architecture import DEFAULT
from .contexts import Event
from .model import scratch
from .relational import V3
from .scan import Row

PEOPLE = ("boy", "girl", "man", "woman", "teacher", "doctor")
ITEMS = ("key", "ball", "car", "box", "book", "map")
COLORS = ("red", "blue", "green", "black", "white", "gold")
TASKS = ("owner", "item", "compose")
LOOPS = 4


@dataclass(frozen=True)
class Example:
    scope: Scope
    records: tuple[str, ...]
    prompt: str
    answer: str


def example(index, task, split="train", edit="base"):
    """Vary facts, never disclose the target index, derived answer, or alternatives to the reader."""
    if split not in ("train", "development") or index < 0 or task not in TASKS:
        raise ValueError("Unknown supplied-evidence example")
    scope = Scope(f"supplied/{split}/{index}", split)
    rng = Random(seed(scope.world))
    # Both partitions use all six colors. Only development contains unmixed triples.
    while True:
        colors = rng.sample(COLORS, 3)
        unmixed = len({COLORS.index(p) % 2 for p in colors}) == 1
        if unmixed == (split == "development"):
            break
    items = rng.sample(ITEMS, 4)
    people = rng.sample(PEOPLE, 4)
    order = rng.sample(range(6), 6)
    holders, objects, painted = people[:3], items[:3], items[:3]
    query = 0
    if edit == "binding":
        objects[0], objects[1] = objects[1], objects[0]
    elif edit == "property":
        colors[0], colors[1] = colors[1], colors[0]
    elif edit == "irrelevant":
        colors[1], colors[2] = colors[2], colors[1]
    elif edit == "reorder":
        order.reverse()
    elif edit == "question":
        query = 1
    elif edit in ("missing_owner", "other_owner"):
        holders[0 if edit == "missing_owner" else 1] = people[3]
    elif edit in ("missing_item", "other_item"):
        painted[0 if edit == "missing_item" else 1] = items[3]
    elif edit != "base":
        raise ValueError("Unknown evidence edit")
    ownership = dict(zip(holders, objects))
    paint = dict(zip(painted, colors))
    text = [f"The {p} has the {o}." for p, o in ownership.items()]
    text += [f"The {o} is {c}." for o, c in paint.items()]
    who, what = people[query], items[query]
    if task == "owner":
        prompt, answer = f"The {who} has the", ownership.get(who)
    elif task == "item":
        prompt, answer = f"The {what} is", paint.get(what)
    else:
        prompt, answer = f"The color for the {who} is", paint.get(ownership.get(who))
    return Example(scope, tuple(text[j] for j in order), prompt, answer or "?")


def training_batch(step, size, steps):
    if not 0 <= step < steps or size < 8 or size % 8:
        raise ValueError("Expected full eight-example groups")
    cycle = TASKS[:2] if step < steps // 5 else (*TASKS[:2], *("compose",) * 4)
    task = cycle[step % len(cycle)]
    batch = []
    for i in range(size):
        index = step * size + i
        edit = "base"
        if task == "compose" and i % 8 < 2:
            side = ("owner", "item")[seed("side", index // 8) % 2]
            edit = ("missing_" if i % 8 == 0 else "other_") + side
        batch.append(example(index, task, edit=edit))
    return batch


def target(tok, answer):
    ids = tok.encode(("?" if answer == "?" else " " + answer) + "\n")
    if len(ids) != 2 or ids[-1] != tok.token_to_id("\n"):
        raise ValueError("Expected single-token observation and newline")
    return ids


def inputs(tok, examples, device):
    """Pack only visible synthetic records. No search, gold markers or shared mutable history."""
    store = TokenIdEpisodicStore(max_episodes=6 * len(examples))
    selections, prompts = [], []
    for e in examples:
        records = [(s, tok.encode(s)) for s in e.records]
        if len(records) != 6 or sum(len(ids) for _, ids in records) > 96:
            raise ValueError("Expected six complete records within the Fork B budget")
        selections.append([[store.add_episode(s, ids) for s, ids in records]])
        prompts.append([*tok.encode(e.prompt), *tok.reg_ids])
    x = torch.tensor(prompts, device=device)
    prefix = x.size(1) - len(tok.reg_ids)
    memory = pack_chunk_episodes(store, selections, k_mem=96, chunk_size=x.size(1) + 1, pad_id=tok.pad_id)
    # Fork A closes one visible prompt per fresh world. It cannot see the supplied pages or answer here.
    rows = tuple(Row(e.scope, (Event("prompt", 0, prefix),), prefix) for e in examples)
    return x, memory.to(device), rows


def mask(length, prefix, device):
    return torch.from_numpy(build_prefix_lm_allow_mask(length, prefix)).to(device)


def loss(model, tok, examples):
    if any(e.scope.split != "train" for e in examples):
        raise ValueError("Development examples are read-only")
    device = model.embedder.logit_gain.device
    x, memory, rows = inputs(tok, examples, device)
    answers = torch.tensor([target(tok, e.answer) for e in examples], device=device)
    x = torch.cat([x, answers[:, :1]], dim=1)
    labels = torch.full_like(x, -100)
    labels[:, -2:] = answers
    prefix = rows[0].prefix
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        value, metrics = model.compute_loss(
            x,
            labels,
            rows=rows if model.cell else (),
            prefix_len=prefix,
            mem_batch=memory,
            attention_allow_mask=mask(x.size(1), prefix, device),
            num_loops=LOOPS,
            checkpoint_loops=False,
        )
    if model.cell and metrics["completed_events"] != len(rows):
        raise RuntimeError("Missing Fork A observations")
    return value, x.numel(), int(memory.chunk_tok_valid.sum())


def fresh(arm, *, init_seed=1701):
    if arm not in ("U", "D"):
        raise ValueError("Unknown Phase 1 arm")
    return scratch("U" if arm == "U" else "BACA", seed=init_seed, gain=0.125, design=DEFAULT if arm == "U" else V3())


def train(tok, arm, device, steps, size, output, *, init_seed=1701):
    fit(fresh(arm, init_seed=init_seed), tok, arm, device, steps, size, output, training_batch)


def fit(model, tok, arm, device, steps, size, output, batches):
    """Shared optimizer and token accounting for supplied-evidence research protocols."""
    model = model.to(device).train()
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1, new_branch=model.cell)
    schedule = WSDSchedule(steps, max(1, steps // 20), steps // 5)
    stream, positions, sources, curve = "", 0, 0, []
    recent = []
    for step in range(steps):
        batch = batches(step, size, steps)
        stream = digest([stream, repr(batch)])
        opt.zero_grad()
        opt.set_lr_multiplier(schedule.lr_multiplier(step))
        value, count, source_count = loss(model, tok, batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        positions += count
        sources += source_count
        recent.append(float(value.detach()))
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            curve.append(dict(step=step + 1, mean_nll=sum(recent) / len(recent), batches=len(recent)))
            print(arm, curve[-1], flush=True)
            recent.clear()
    stats = dict(
        steps=steps,
        size=size,
        stream=stream,
        input_positions=positions,
        evidence_tokens=sources,
        ntp_targets=steps * size * 2,
        curve=curve,
        parameters=model.counts()["inference_total"],
        fingerprint=_fingerprint(model),
        arm=arm,
        seed=model.seed,
        tokenizer=TOKENIZER,
        loops=LOOPS,
    )
    with output.open("xb") as f:
        torch.save(dict(weights=model.state_dict(), stats=stats), f)


def load(tok_path):
    if sha(tok_path) != TOKENIZER:
        raise ValueError("Expected pinned V8K tokenizer")
    return DevelopmentalTokenizer.load(str(tok_path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--init-seed", type=int, default=1701, help="Shared initialization only. The stream stays fixed.")
    args = p.parse_args()
    tokenizer = load(args.tokenizer)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("U", "D"):
        train(tokenizer, name, "cuda", args.steps, args.size, args.output / f"{name}.pt", init_seed=args.init_seed)
