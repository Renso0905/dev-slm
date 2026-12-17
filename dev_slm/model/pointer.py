"""Three-output Coda. Copy decisions share the ordinary emitted-token history."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dev_slm.config import POINTER_RANK
from dev_slm.memory.batcher import EpisodicMemoryBatch

MAX_SPAN = 12
NEG_INF = float("-inf")


@dataclass
class Sources:
    """Leading axis is batch times pool count. Keys are projected only once per pool."""

    ids: Tensor
    origins: Tensor
    valid: Tensor
    pairs: Tensor
    start: Tensor
    end: Tensor

    def select(self, index) -> Sources:
        return Sources(*(getattr(self, f.name)[index] for f in fields(self)))

    def expand_batch(self, size: int) -> Sources:
        return Sources(*(getattr(self, f.name).expand(size, *getattr(self, f.name).shape[1:]) for f in fields(self)))


def _masked_logsumexp(x: Tensor, mask: Tensor) -> Tensor:
    # Never differentiate logsumexp(-inf, ..., -inf) for an absent action.
    any_valid = mask.any(-1, keepdim=True)
    values = x.masked_fill(~mask, NEG_INF).masked_fill(~any_valid, 0)
    return values.logsumexp(-1).masked_fill(~any_valid.squeeze(-1), NEG_INF)


def _masked_log_softmax(x: Tensor, mask: Tensor) -> Tensor:
    return x.masked_fill(~mask, torch.finfo(x.dtype).min).log_softmax(-1).masked_fill(~mask, NEG_INF)


def sequence_logp(actions: Tensor) -> Tensor:
    """Sum all segmentations per row. Ignored labels are unit-weight one-step transitions."""
    batch, length, width = actions.shape
    forward = [actions.new_zeros(batch)]
    for end in range(1, length + 1):
        count = min(width, end)
        candidates = torch.stack(forward[-count:], -1)
        # Start positions in increasing order correspond to lengths count, ..., 1.
        scores = actions[:, end - count : end, :count].flip(-1).diagonal(dim1=1, dim2=2)
        forward.append((candidates + scores).logsumexp(-1))
    return forward[-1]


class PointerCoda(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.router = nn.Linear(d_model, 3)
        nn.init.zeros_(self.router.weight)
        with torch.no_grad():
            self.router.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))
        self.q_start, self.q_end, self.k_start, self.k_end = (
            nn.Linear(d_model, POINTER_RANK, bias=False) for _ in range(4)
        )

    def encode(self, batch: EpisodicMemoryBatch, states: Tensor) -> Sources | None:
        if batch.origins is None:
            return None
        index = batch.chunk_tok_flat_idx.flatten(0, 1)
        ids = batch.unique_ep_ids.flatten()[index]
        origins = batch.origins.flatten(0, 1)
        valid = batch.chunk_tok_valid.flatten(0, 1) & batch.unique_ep_mask.flatten()[index]
        # The pinned V8K vocabulary reserves 0..15 and 272 is the newline stop.
        valid = valid & (origins >= 0).all(-1) & (ids >= 16) & (ids != 272)
        adjacent = (origins[:, 1:] - origins[:, :-1] == origins.new_tensor([0, 0, 1, 0])).all(-1)
        # Cumulative AND makes every interior token, join and version part of the mask.
        links = adjacent & valid[:, 1:]
        band = F.pad(links, (0, MAX_SPAN - 1)).unfold(1, MAX_SPAN - 1, 1)
        pairs = valid.unsqueeze(-1) & band.cumprod(-1).bool()
        with torch.autocast(states.device.type, enabled=False):
            x = states.flatten(0, 1)[index].float()
            return Sources(ids, origins, valid, pairs, self.k_start(x), self.k_end(x))

    def scores(self, hidden: Tensor, src: Sources) -> tuple[Tensor, Tensor, Tensor]:
        """Return log probabilities [B,T,3], [B,T,K] and [B,T,K,11]."""
        with torch.autocast(hidden.device.type, enabled=False):
            h = hidden.float()
            a = self.q_start(h) @ src.start.transpose(1, 2) / sqrt(POINTER_RANK)
            b = self.q_end(h) @ src.end.transpose(1, 2) / sqrt(POINTER_RANK)
            spans = a.unsqueeze(-1) + F.pad(b[..., 1:], (0, MAX_SPAN - 1)).unfold(-1, MAX_SPAN - 1, 1)
            token_ok = src.valid.any(-1)
            span_ok = src.pairs.flatten(1).any(-1)
            mask = torch.stack([torch.ones_like(token_ok), token_ok, span_ok], -1)
            route = _masked_log_softmax(self.router(h), mask[:, None])
            token = _masked_log_softmax(a, src.valid[:, None])
            span = _masked_log_softmax(spans.flatten(2), src.pairs.flatten(1)[:, None]).view_as(spans)
            return route, token, span

    def _matches(self, h: Tensor, targets: Tensor, src: Sources, embedder) -> Tensor:
        route, token, span = self.scores(h, src)
        y = targets[..., 0]
        vocab = embedder.project_logits(h).float().log_softmax(-1)
        gen = vocab.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        match = (src.ids[:, None] == y.unsqueeze(-1)) & src.valid[:, None]
        single = torch.logaddexp(route[..., 0] + gen, route[..., 1] + _masked_logsumexp(token, match))
        single = single.masked_fill(y == -100, 0.0)
        # Compare only the band, never the full K x K matrix. A special/ignored ID breaks a run.
        runs = F.pad(src.ids, (0, MAX_SPAN - 1), value=-1).unfold(1, MAX_SPAN, 1)
        equal = runs[:, None] == targets.unsqueeze(2)
        matches = equal.cumprod(-1).bool()[..., 1:] & src.pairs[:, None]
        multi = _masked_logsumexp(span.transpose(-1, -2), matches.transpose(-1, -2))
        return torch.cat([single.unsqueeze(-1), route[..., 2:] + multi], -1)

    def log_likelihood(self, h: Tensor, labels: Tensor, memory, embedder, chunk_tokens: int = 4096) -> Tensor:
        """Compute fp32 action scores in slices, then sum paths across the whole response."""
        batch, length = labels.shape
        targets = F.pad(labels, (0, MAX_SPAN - 1), value=-100).unfold(1, MAX_SPAN, 1)
        pools = memory.n_chunks
        step = memory.chunk_size if pools > 1 else length
        if pools > 1 and (length + step - 1) // step != pools:
            raise ValueError("Memory pool count does not match the scored sequence")
        actions = []
        for start in range(0, length, step):
            src = memory.sources.select(slice(start // step, None, pools))
            stride = max(1, chunk_tokens // batch)
            for t in range(start, min(start + step, length), stride):
                end = min(t + stride, start + step)
                args = (h[:, t:end], targets[:, t:end], src, embedder)
                if self.training and h.requires_grad:
                    actions.append(checkpoint(self._matches, *args, use_reentrant=False))
                else:
                    actions.append(self._matches(*args))
        return sequence_logp(torch.cat(actions, 1))

    @torch.no_grad()
    def choose(self, hidden, src, embedder, remaining, stop_ids, temperature=0.0, top_k=0):
        """Merge identical emissions before sampling or greedy selection, including duplicate spans."""
        route, token, span = self.scores(hidden, src)
        weights = route[0, 0].exp()
        singles = weights[0] * embedder.project_logits(hidden)[0, 0].float().softmax(-1)
        singles.scatter_add_(0, src.ids[0], weights[1] * token[0, 0].exp())
        ids = src.ids[0].tolist()
        spans = {}
        mass = (weights[2] * span[0, 0].exp()).tolist()
        for i, row in enumerate(mass):
            for length, prob in enumerate(row[: remaining - 1], 2):
                if prob:
                    action = tuple(ids[i : i + length])
                    if not stop_ids.intersection(action):
                        spans[action] = spans.get(action, 0.0) + prob
        all_probs = torch.cat([singles, singles.new_tensor(list(spans.values()))])
        if temperature > 0:
            logits = all_probs.log() / temperature
            if 0 < top_k < logits.numel():
                logits = logits.masked_fill(logits < logits.topk(top_k).values[-1], NEG_INF)
            choice = int(torch.multinomial(logits.softmax(-1), 1))
        else:
            choice = int(all_probs.argmax())
        if choice < len(singles):
            emitted = [choice]
        else:
            emitted = list(tuple(spans)[choice - len(singles)])
        return emitted, weights.tolist()
