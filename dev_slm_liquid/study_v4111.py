"""Causal next-token study over naturally occurring prefixes inside filtered stories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v419 import load_bundle
from .context_v4111 import ContextReader, Similarity, next_token_loss, repair
from .language_v418 import documents
from .relations_v419 import inflections
from .study_v412 import SEEDS
from .supplied import load

CACHE = "a0fa5c041cffecbdd44fcbb19847a5a72d7239f998dfcea1dfff540e6473e928"
RESERVED = "own notice keep watch hold observe carry spot possess view grasp glimpse".split()
ARMS = ("v419", "coverage", "verb", "context")
BATCH = 128
STEPS = 256
WIDTH = 8


def filtered(path, cache):
    if not cache.exists():
        words, ids, lengths, _ = documents(path)
        with cache.open("xb") as f:
            np.savez(f, words=words, ids=ids, lengths=lengths)
    if hashlib.sha256(cache.read_bytes()).hexdigest() != CACHE:
        raise ValueError("Unverified filtered story stream")
    with np.load(cache, allow_pickle=False) as data:
        return data["words"].tolist(), data["ids"], data["lengths"]


def reader(root, tok, seed, arm, weights=None):
    if arm not in ARMS:
        raise ValueError("Unknown reader")
    path = root / str(seed) / "v419.pt"
    model = load_bundle(path)
    archive = json.loads(Path("reports/bi_liquid_v419.json").read_text())
    if model.seed != seed or _fingerprint(model) != archive["runs"][f"{seed}_v419"]["fingerprint"]:
        raise ValueError("Wrong frozen reference")
    walk = model.cell.binding.walk
    if arm != "v419":
        language = torch.load(path, weights_only=True, map_location="cpu")["baseline"]["language"]
        walk.predicates = repair(tok, language, walk.predicates)
    if arm in ("verb", "context"):
        module = Similarity(arm == "context")
        module.load_state_dict(weights, strict=True)
        walk.predicates = ContextReader(walk.predicates, module).eval()
    entries = sum(p.numel() for p in model.parameters())
    entries += sum(t.numel() for mod in (walk.stories, walk.predicates) for t in mod.buffers())
    if entries >= 2_500_000:
        raise ValueError("Exceeded inference budget")
    return model, entries


def stream(tok, walk, words, ids, lengths):
    # Preceding word, predicate, article, next BPE. No lookup across document boundaries.
    pieces = [tok.encode_word(w) for w in words]
    keys = torch.tensor([sum(v * 8192**i for i, v in enumerate(reversed(p))) if len(p) <= 4 else 0 for p in pieces])
    tokens = torch.tensor([p[0] for p in pieces])
    predicates = walk.predicates.lookup(keys)
    args = walk.stories.lookup(keys)
    vocab = set(words)
    reserved = {word for v in RESERVED for word in inflections(v, vocab)}
    eligible = predicates.ne(0).any(1).numpy() & np.array([w not in reserved for w in words])
    articles = np.array([w in ("the", "a", "an") for w in words])
    positions = np.flatnonzero(articles[ids[2:-1]] & eligible[ids[1:-2]]) + 2
    ends = lengths.cumsum()
    doc = np.searchsorted(ends, positions, side="right")
    keep = (positions >= ends[doc] - lengths[doc] + 2) & (positions + 1 < ends[doc])
    doc, positions = doc[keep], positions[keep]
    counts = np.bincount(doc, minlength=len(ends))
    rank = np.arange(len(doc)) - (counts.cumsum() - counts)[doc]
    matrix = np.zeros((len(ends), WIDTH), dtype=np.int64)
    matrix[doc[rank < WIDTH], rank[rank < WIDTH]] = positions[rank < WIDTH]
    matrix = matrix[counts >= 2][: BATCH * STEPS]
    if len(matrix) < BATCH * STEPS:
        raise ValueError(f"Insufficient documents: {len(matrix)}")
    indices = torch.from_numpy(ids).long()
    at = torch.from_numpy(matrix)
    valid = at > 0
    # The validity mask excludes padding from both attention and loss.
    data = (predicates[indices[at - 1]], args[indices[at - 2]], tokens[indices[at + 1]], valid)
    stats = dict(
        documents=len(matrix),
        events=int(valid.sum()),
        targets=int(valid[:, 1:].sum()),
        fingerprint=hashlib.sha256(matrix.tobytes()).hexdigest(),
    )
    return data, stats


def train(data, seed, contextual):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        module = Similarity(contextual)
    initial = _fingerprint(module)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0.1)
    losses = []
    for start in range(0, len(data[0]), BATCH):
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(module, *(t[start : start + BATCH] for t in data))
        loss.backward()
        if not start:
            gradient = {k: float(p.grad.norm()) for k, p in module.named_parameters()}
            if min(gradient.values()) <= 0:
                raise ValueError("Disconnected scorer")
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return module.state_dict(), dict(
        initial=initial,
        final=_fingerprint(module),
        gradient=gradient,
        mean_nll=float(np.mean(losses)),
        updates=len(losses),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "stories", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tok = load(args.tokenizer)
    base, size = reader(args.root, tok, SEEDS[0], "coverage")
    data, stats = stream(tok, base.cell.binding.walk, *filtered(args.stories, args.out / "filtered.npz"))
    print(size, stats, flush=True)
    for seed in SEEDS:
        for arm in ("verb", "context"):
            weights, training = train(data, seed, arm == "context")
            print(seed, arm, training, flush=True)
            with (args.out / f"{seed}.{arm}.pt").open("xb") as f:
                torch.save(dict(seed=seed, arm=arm, weights=weights, stream=stats, training=training), f)
