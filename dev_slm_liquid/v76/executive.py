"""Differentiable decision scores with a bounded, discrete execution interface."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear, unit

from .spec import HEADS, RANK


def cell(width):
    return nn.Sequential(linear(width, RANK), nn.Tanh(), linear(RANK, width))


class Executive(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.state = cell(width)
        self.heads = nn.ModuleDict({name: cell(width) for name in HEADS})

    def forward(self, q, previous, options):
        # One state per forward call. Nothing is written to model parameters.
        state = unit(q + self.state(unit(q + previous)).float())
        views = {name: head(state).float() for name, head in self.heads.items() if name not in options.disabled}
        return Decisions(state, views)


@dataclass
class Decisions:
    state: torch.Tensor
    views: dict

    def view(self, name):
        return self.views.get(name, torch.zeros_like(self.state))

    def scores(self, name, keys):
        # Normalize keys, keeping the learned magnitude of the decision.
        return F.normalize(keys.float(), dim=-1) @ self.view(name)

    def address(self, model, ids):
        return model.tokens(torch.as_tensor(ids, device=self.state.device, dtype=torch.long)).float().mean(0)

    def next_lookup(self, model, path, prompt):
        """Revisit the anchor or pursue a pending predicate or an admitted bridge."""
        if "decompose" not in self.views:
            return (), torch.zeros_like(self.state)
        pending = path.remaining or (() if path.hops else prompt)
        candidates = [(i,) for i in dict.fromkeys(pending) if i >= 16]
        if path.bridge:
            candidates.append(path.bridge)
        if not candidates:
            return (), torch.zeros_like(self.state)
        keys = torch.stack([self.address(model, ids) for ids in candidates])
        scores = self.scores("decompose", keys)
        chosen = candidates[int(scores.detach().argmax())]
        return chosen, unit(scores.softmax(0) @ keys)

    def steer(self, model, terms):
        ids = tuple(dict.fromkeys(i for i in terms if i >= 16))
        if not ids or "query" not in self.views:
            return (), self.view("query")
        keys = model.tokens(torch.tensor(ids, device=self.state.device)).float()
        scores = self.scores("query", keys)
        # Both the lexical query and the live differentiable dense query change.
        chosen = tuple(ids[i] for i in scores.detach().argsort(descending=True, stable=True)[:3].tolist())
        return chosen, self.view("query") + unit(scores.softmax(0) @ keys)

    def rank_edges(self, vectors):
        if not vectors:
            return {}, torch.zeros_like(self.state)
        subjects, relations, objects = (torch.stack(x).float() for x in zip(*vectors.values(), strict=True))
        keys = torch.cat([subjects + relations, objects + relations])
        values = torch.cat([objects, subjects])
        rel = self.scores("relation", keys)
        hyp = self.scores("hypothesis", values + 0.5 * keys)
        total = rel + hyp
        n = len(vectors)
        scores = {(i, rev): float(total[j + rev * n].detach()) for j, i in enumerate(vectors) for rev in (0, 1)}
        return scores, total.softmax(0) @ values
