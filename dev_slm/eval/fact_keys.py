"""Paired frozen-weight test of group vs per-observation bias from a single joint encoding."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.eval.continuation import sha
from dev_slm.eval.m10_diagnostics import select_screened_pools, world_bootstrap_ci
from dev_slm.eval.torch_backend import extract_episodic_query_text, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.association import evidence_groups
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import BUDGET, SHARDS


@dataclass(frozen=True)
class Trial:
    prompt: str
    facts: tuple[str, ...]
    choices: tuple[str, str]
    target: int


def trials(task, words, reverse):
    """Four choices per world. Swap both roles or vary the two links independently."""
    a, b, c, d, e, f = words
    if task in ("cube_time", "cube_opp"):
        temporal = task == "cube_time"
        predicate = "comes before" if temporal else "is the opposite of"
        cue = "comes after" if temporal else "word means the same as"
        for i, j in product(range(2), repeat=2):
            mids, ends = (b, e), (c, f)
            edges = [(a, mids[i]), (d, mids[1 - i]), (b, ends[j]), (e, ends[1 - j])]
            facts = tuple(f"{x} {predicate} {y}." for x, y in edges)
            yield Trial(f"Question: Which {cue} {a}?\nAnswer:", facts[::-1] if reverse else facts, ends, i ^ j)
        return
    for mid, end in ((b, c), (c, b)):
        facts = [f"{a} is the opposite of {mid}.", f"{mid} is the opposite of {end}."]
        cues = ("word is the opposite of", "word means the same as")
        if task in ("one", "one_joint"):
            facts[1] = f"{a} means the same as {end}."
        elif task == "balanced":
            facts.append(f"{end} is near {d}.")
        elif task == "time":
            facts = [f"{a} comes before {mid}.", f"{mid} comes before {end}."]
            cues = ("comes right after", "comes last after")
        elif task != "two":
            raise ValueError(task)
        if reverse:
            facts.reverse()
        for target, cue in enumerate(cues):
            yield Trial(f"Question: Which {cue} {a}?\nAnswer:", tuple(facts), (mid, end), target)


def pack(rows, tok, force_joint):
    """Derive all span boundaries from the original facts before scoring either candidate."""
    store = TokenIdEpisodicStore(max_episodes=4 * len(rows))
    packed = []
    ids = torch.full((len(rows), 1, BUDGET), -1, dtype=torch.long)
    for index, row in enumerate(rows):
        src = TokenIdEpisodicStore(max_episodes=4)
        for fact in row.facts:
            src.add_episode(fact, tok.encode(fact))
        order = src.all_episode_ids()
        groups = (
            [order]
            if force_joint
            else evidence_groups(src, order, extract_episodic_query_text(row.prompt), budget=BUDGET)
        )
        if sorted(e for g in groups for e in g) != sorted(order):
            raise ValueError("Incomplete evidence")
        chunks = []
        offset = 0
        for group in groups:
            span = []
            for eid in group:
                tokens = src.get(eid).token_ids
                ids[index, 0, offset : offset + len(tokens)] = eid
                offset += len(tokens)
                span.extend(tokens)
            chunks.append(store.add_episode("", span))
        if offset > BUDGET:
            raise ValueError("Truncated observation")
        packed.append([chunks])
    size = len(tok.encode(rows[0].prompt)) + len(tok.reg_ids) + 1
    memory = pack_chunk_episodes(store, packed, chunk_size=size, k_mem=BUDGET, pad_id=tok.pad_id)
    if memory is None or not torch.equal(memory.chunk_tok_valid, ids >= 0):
        raise ValueError("Unaligned fact boundaries")
    return memory, ids


def margins(model, tok, rows, force_joint, device, *, group_only=False):
    """Score group keys and optionally rescore the same attention K/V with per-fact keys."""
    memory, ids = pack(rows, tok, force_joint)
    prefixes = [tok.encode(r.prompt) for r in rows]
    width = len(prefixes[0])
    inp = torch.tensor([p + list(tok.reg_ids) for p in prefixes], device=device)
    mask = torch.from_numpy(build_prefix_lm_allow_mask(inp.shape[1] + 1, width)).to(device)
    choices = []
    for row, prefix in zip(rows, prefixes, strict=True):
        tokens = [tok.encode(row.prompt + " " + word + "\n") for word in row.choices]
        if any(t[:width] != prefix or len(t) != width + 2 for t in tokens):
            raise ValueError("Expected one label token and a newline")
        choices.append([t[width:] for t in tokens])
    labels = torch.tensor(choices, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        encoded = model.encode_episodic_memory(memory.to(device), fact_ids=None if group_only else ids.to(device))
        results = []
        for enc in ((encoded,) if group_only else (replace(encoded, k_tok_live=None), encoded)):
            scores = []
            for pair in labels.unbind(1):
                x = torch.cat([inp, pair[:, :1]], dim=1)
                h, _, _ = model.forward_hidden(x, num_loops=8, attention_allow_mask=mask, encoded_mem=enc)
                logp = model.embedder.project_logits(h[:, -2:]).float().log_softmax(-1)
                scores.append(logp.gather(2, pair.unsqueeze(-1)).sum((1, 2)))
            results.append(scores[0] - scores[1])
    sign = np.array([1 - 2 * r.target for r in rows])
    return torch.stack(results).float().cpu().numpy() * sign


def summarize(deltas, cube):
    if not np.isfinite(deltas).all():
        raise ValueError("Nonfinite margin")
    hits = deltas > 0
    all_four = hits.all(-1)
    pairs = hits.reshape(2, -1, 2).all(-1)
    out = {}
    for i, name in enumerate(("group", "fact")):
        out[name] = dict(all_four=int(all_four[i].sum()), ties=int((deltas[i] == 0).sum()))
        if not cube:
            out[name]["pairs"] = int(pairs[i].sum())
    rate = all_four if cube else pairs.reshape(2, -1, 2).mean(-1)
    out["paired_change"] = world_bootstrap_ci((rate[1].astype(float) - rate[0]).tolist(), seed=42, n_resamples=5000)
    return out


@torch.no_grad()
def evaluate(run, device, n_worlds=128, seed=84624):
    path = run / "checkpoint_final.pt"
    model, _ = load_checkpoint_model(path, device=device)
    model.core.merge_entry_lora_for_inference()
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    fresh = select_screened_pools(tok)["fresh"]
    rng = random.Random(seed)
    worlds = [rng.sample(fresh, 6) for _ in range(n_worlds)]
    scores = {}
    for task in ("one", "one_joint", "two", "balanced", "time", "cube_time", "cube_opp"):
        items = [r for i, w in enumerate(worlds) for r in trials(task, w, i % 2)]
        by_length = defaultdict(list)
        for i, row in enumerate(items):
            by_length[len(tok.encode(row.prompt))].append(i)
        delta = np.empty((2, len(items)))
        for indices in by_length.values():
            for start in range(0, len(indices), 64):
                idx = indices[start : start + 64]
                delta[:, idx] = margins(model, tok, [items[i] for i in idx], task == "one_joint", device)
        scores[task] = summarize(delta.reshape(2, n_worlds, 4), task.startswith("cube_"))
        print(task, scores[task], flush=True)
    return dict(
        checkpoint=sha(path), tokenizer=sha(SHARDS / "tokenizer.json"), worlds=n_worlds, seed=seed, scores=scores
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    result = evaluate(args.run, torch.device(args.device))
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
