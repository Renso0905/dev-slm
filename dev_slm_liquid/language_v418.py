"""Train compact distributional word vectors on a pinned TinyStories training prefix."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.development_sources import FILTER
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, extract_lexical_terms

from .supplied import load

RELEASE = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
PREFIX = "7b9fd9cf4353dd4d58a03469576af7f16918fb2609713850b1076bb756ad5eaa"
WIDTH = 48
VOCAB = 8192
WORD = re.compile("[a-z]+")
# Exclude recognizable evaluation framing in addition to the project's chain filter.
FRAME = re.compile(r"\b(?:the (?:item|object|color|person) (?:of )?the|to light the indicator|i press)\b")
CHAINS = [set(c.nodes) for c in HELD_OUT_CHAIN_SPECS]


def clean_words(text):
    if not FILTER.is_safe_document(text):
        return []
    # Reject even adjacent pairs, anywhere in the document, before permutation.
    terms = set(extract_lexical_terms(text))
    if any(len(nodes & terms) > 1 for nodes in CHAINS):
        return []
    words = WORD.findall(text.lower())
    terms.update(words)
    if FRAME.search(" ".join(words)) or any(len(nodes & terms) > 1 for nodes in CHAINS):
        return []
    return words


def documents(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PREFIX:
        raise ValueError("Expected the pinned 160 MiB training prefix")
    seen, vocab, words, lengths = set(), {}, [], []
    counts = Counter()
    for raw in data.split(b"<|endoftext|>")[:-1]:
        counts["complete"] += 1
        tokens = clean_words(raw.decode("utf8"))
        if len(tokens) < 3:
            counts["excluded"] += 1
            continue
        key = hashlib.sha256(" ".join(tokens).encode()).digest()
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        lengths.append(len(tokens))
        words.append(np.fromiter((vocab.setdefault(t, len(vocab)) for t in tokens), np.int32, count=len(tokens)))
    ids = np.concatenate(words)
    counts.update(admitted=len(seen), words=int(ids.size), types=len(vocab))
    return list(vocab), ids, np.array(lengths), dict(counts)


def windows(ids, lengths, shuffled):
    # Fixed-length, within-story permutation. Both arms have identical word counts.
    ids = ids.copy()
    offsets = np.cumsum(lengths)
    if offsets[-1] != len(ids):
        raise ValueError("Incomplete document ledger")
    if shuffled:
        rng = np.random.default_rng(418)
        start = 0
        for stop in offsets:
            rng.shuffle(ids[start:stop])
            start = stop
    for distance in (1, 2):
        left = ids[:-distance]
        right = ids[distance:]
        valid = np.ones(len(left), dtype=bool)
        for k in range(distance):
            valid[offsets[:-1] - k - 1] = False
        yield left[valid], right[valid]


def fit(ids, lengths, shuffled):
    """Factor positive pointwise mutual information for preceding and following words."""
    features = []
    context = 1024
    for left, right in windows(ids, lengths, shuffled):
        for a, b in ((left, right), (right, left)):
            ok = (a < VOCAB) & (b < context)
            flat = a[ok] * context + b[ok]
            counts = np.bincount(flat, minlength=VOCAB * context).reshape(VOCAB, context)
            joint = torch.from_numpy(counts).float()
            expected = joint.sum(0).clamp_min(1) / joint.sum().clamp_min(1)
            ratio = joint / joint.sum(1, keepdim=True).clamp_min(1) / expected
            features.append(ratio.clamp_min(1).log() * (joint / (joint + 5)))
    x = torch.cat(features, 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(418)
        u, s, _ = torch.svd_lowrank(x, q=WIDTH + 16, niter=5)
    return torch.nn.functional.normalize(u[:, :WIDTH] * s[:WIDTH].sqrt(), dim=1)


def train(tok, path, root):
    words, ids, lengths, stats = documents(path)
    freq = np.bincount(ids)
    order = np.argsort(-freq, kind="stable")
    rank = np.empty_like(order, dtype=np.int32)
    rank[order] = np.arange(len(order))
    ids = rank[ids]
    # Selection depends only on frequency and tokenization, never on the probe vocabulary.
    keys = [tuple(tok.encode_word(words[i])) for i in order[:VOCAB]]
    keep = [j for j, key in enumerate(keys) if len(key) <= 4 and freq[order[j]] >= 10]
    codes = torch.tensor([[0] * (4 - len(keys[j])) + list(keys[j]) for j in keep])
    meta = dict(stats, prefix=PREFIX, release=RELEASE, rows=len(keep), width=WIDTH)
    print(meta, flush=True)
    for mode in ("stories", "shuffled"):
        matrix = fit(ids, lengths, mode == "shuffled")[keep]
        fingerprint = hashlib.sha256(codes.numpy().tobytes() + matrix.numpy().tobytes()).hexdigest()
        with (root / f"{mode}.pt").open("xb") as out:
            torch.save(dict(keys=codes, vectors=matrix, stats=dict(meta, mode=mode, fingerprint=fingerprint)), out)
        print(mode, fingerprint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    train(load(args.tokenizer), args.prefix, args.root)
