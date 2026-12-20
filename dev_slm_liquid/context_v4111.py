"""Matched context and verb-only scores against a frozen story table (#60)."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .relations_v419 import IRREGULAR, PredicateReader, inflections
from .semantics import packed


def repair(tok, language, table):
    """Infer missing third-person forms from attested base and past. Avoid noun plural pairs."""
    keys, vectors = language["keys"], language["vectors"]
    vocab = {tok.decode([i for i in row if i]).strip(): i for i, row in enumerate(keys.tolist())}
    candidates = []
    used = set(table.index.tolist())
    for word in sorted(vocab):
        if word in IRREGULAR or len(word) < 3 or not (word.isascii() and word.isalpha() and word.islower()):
            continue
        forms = inflections(word, vocab)
        found = [vocab[w] for w in forms if w in vocab]
        if len(found) != 2 or forms[2] not in vocab:
            continue
        pieces = [tok.encode_word(w) for w in forms]
        if any(not 1 <= len(p) <= 4 for p in pieces):
            continue
        codes = packed(torch.tensor([[0] * (4 - len(p)) + list(p) for p in pieces])).tolist()
        if not used.intersection(codes):
            candidates.append((codes, found))
    counts = Counter(k for codes, _ in candidates for k in codes)
    indices, families, centers = [], [], []
    for codes, found in candidates:
        if all(counts[k] == 1 for k in codes):
            centers.append(vectors[found].mean(0))
            indices.extend(codes)
            families.extend([len(table.centers) + len(centers)] * 3)
    if not centers:
        return table
    index, order = torch.cat((table.index, torch.tensor(indices))).sort()
    return PredicateReader(
        index,
        torch.cat((table.families, torch.tensor(families)))[order],
        torch.cat((table.centers, F.normalize(torch.stack(centers), dim=-1))),
        table.continuation,
    ).eval()


class Similarity(nn.Module):
    """The ablation substitutes the verb for the left context at equal capacity."""

    def __init__(self, contextual):
        super().__init__()
        self.contextual = contextual
        self.verb = nn.Linear(48, 32, bias=False)
        self.argument = nn.Linear(48, 32, bias=False)
        self.mix = nn.Linear(32, 32, bias=False)

    def forward(self, verb, left):
        gate = self.argument(left if self.contextual else verb)
        feature = self.mix(self.verb(verb) * (1 + gate.tanh()))
        # Cosine in the concatenated space averages the old and new comparisons.
        return torch.cat((verb, F.normalize(feature, dim=-1)), -1) * (0.5**0.5)


def next_token_loss(model, verbs, left, tokens, valid):
    """Predict first BPE after an article via a causal copy distribution with uniform smoothing."""
    features = model(verbs, left)
    scores = 8 * (features @ features.transpose(1, 2))
    earlier = torch.ones_like(scores, dtype=torch.bool).tril(-1) & valid[:, None]
    attention = scores.masked_fill(~earlier, -1e9).softmax(-1) * earlier
    matches = tokens[:, :, None] == tokens[:, None]
    probability = 0.9 * (attention * matches).sum(-1) + 0.1 / 8192
    active = valid & earlier.any(2)
    if not active.any():
        raise ValueError("No causal next-token targets")
    return -probability[active].log().mean()


class ContextReader(PredicateReader):
    def __init__(self, table, scorer):
        super().__init__(table.index, table.families, table.centers, table.continuation)
        self.scorer = scorer

    def similarities(self, query, record, anchor, src, stories):
        if stories is None:
            raise ValueError("Context reader requires the original story table")
        q = self.scorer(self.lookup(query), stories.lookup(anchor))
        r = self.scorer(self.lookup(record), stories.lookup(src))
        return q @ r.transpose(1, 2)
