"""Lookup learned distributional vectors for visible words, with literal identities protected."""

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .language_v418 import PREFIX, VOCAB, WIDTH


def packed(pieces):
    result = torch.zeros_like(pieces[..., 0])
    for piece in pieces.unbind(-1):
        result = result * 8192 + piece
    return result


class StoryVectors(nn.Module):
    """One packed integer key and a compact distributional vector per word."""

    def __init__(self, keys, vectors, *, pooled=True):
        super().__init__()
        self.pooled = pooled
        if (
            keys.ndim != 2
            or keys.shape[1] != 4
            or not 0 < len(keys) <= VOCAB
            or vectors.shape != (len(keys), WIDTH)
            or not vectors.isfinite().all()
            or keys.min() < 0
            or keys.max() >= 8192
            or (keys[:, -1] == 0).any()
        ):
            raise ValueError("Invalid lexical table")
        keys, order = packed(keys).sort()
        if keys.unique().numel() != keys.numel():
            raise ValueError("Nonunique word encoding")
        self.register_buffer("index", keys)
        self.register_buffer("vectors", vectors[order])

    def lookup(self, key):
        at = torch.searchsorted(self.index, key.contiguous()).clamp_max(len(self.index) - 1)
        return self.vectors[at] * (self.index[at] == key)[..., None]

    def words(self, ids, visible, starts):
        # At each query position, take the longest known word starting at
        # the requested offset. A visibility gap closes a span permanently.
        result = self.vectors.new_zeros(*starts.shape, WIDTH)
        live = torch.ones_like(starts, dtype=torch.bool)
        key = torch.zeros_like(starts)
        for i in range(4):
            pos = (starts + i).clamp_max(ids.size(1) - 1)
            live = live & (starts + i < ids.size(1)) & visible.gather(2, pos.unsqueeze(-1)).squeeze(-1)
            key = key * 8192 + ids.gather(1, pos)
            vec = self.lookup(key)
            result = torch.where((live & vec.ne(0).any(-1))[..., None], vec, result)
        return result

    def aliases(self, ids, src, visible, source, phrase, seen):
        """Only disambiguate outgoing predicates of a visibly anchored subject."""
        anchored = source[:, None] & seen
        candidates = (anchored.float() @ phrase.float()) > 0
        literal = (candidates & seen).any(-1, keepdim=True)
        match = (ids[:, :, None] == src[:, None]) & source[:, None]
        subject = visible & match.any(-1)[:, None]
        start = subject.int().argmax(-1) + 1
        word = self.words(ids, visible, start)
        scores = (word @ self.lookup(src).transpose(1, 2)).masked_fill(~candidates, -2)
        top = scores.amax(-1, keepdim=True)
        best = scores == top
        runner = scores.masked_fill(best, -2).amax(-1, keepdim=True)
        return best & ~literal & candidates & (top > 0) & (top - runner > 0.05)

    def category(self, ids, src, visible, source, end):
        """A distinctive head noun before the subject can support an earlier endpoint."""
        equal = ids[:, :, None] == src[:, None]
        subject = visible & (equal & source[:, None]).any(-1)[:, None]
        before = subject.long().cumsum(-1) == 0
        eligible = visible & before & ~equal.any(-1)[:, None]
        word = self.words(ids, visible, eligible.int().argmax(-1))
        keys = self.lookup(src)
        if self.pooled:
            # Category information can separate intermediate from terminal nodes.
            # Never break ties between entities with the same structural role.
            intermediate = (source[:, None] & (src[:, :, None] == src[:, None])).any(-1)
            groups = torch.stack((end & intermediate, end & ~intermediate), dim=1).float()
            centers = F.normalize(groups @ keys, dim=-1)
            keys = groups.transpose(1, 2) @ centers
        score = (word @ keys.transpose(1, 2)).masked_fill(~end[:, None], -2)
        active = eligible.any(-1, keepdim=True) & subject.any(-1, keepdim=True)
        if self.pooled:
            # More than one unfamiliar phrase before the subject makes
            # category binding ambiguous. Defer to the original selector.
            starts = eligible & ~F.pad(eligible[..., :-1], (1, 0))
            active = active & (starts.sum(-1, keepdim=True) == 1)
        return score * active


def attach(model, path, mode, *, pooled=True):
    if mode not in ("stories", "shuffled"):
        raise ValueError("Unknown language table")
    data = torch.load(path / f"{mode}.pt", map_location="cpu", weights_only=True)
    return bind(model, data, mode, pooled=pooled)


def bind(model, data, mode, *, pooled=True):
    if mode not in ("stories", "shuffled") or model.training:
        raise ValueError("Expected a frozen language experiment")
    stats, keys, vectors = data["stats"], data["keys"], data["vectors"]
    check = hashlib.sha256(keys.numpy().tobytes() + vectors.numpy().tobytes()).hexdigest()
    if stats["prefix"] != PREFIX or stats["mode"] != mode or stats["fingerprint"] != check:
        raise ValueError("Wrong exposure or changed vectors")
    table = StoryVectors(keys, vectors, pooled=pooled).eval()
    total = model.counts()["inference_total"] + sum(t.numel() for t in table.buffers())
    if total >= 2_500_000:
        raise ValueError("Exceeded v4.1.8 budget")
    model.cell.binding.walk.stories = table.to(model.cell.P.weight.device)
    return {**stats, "inference_entries": total}
