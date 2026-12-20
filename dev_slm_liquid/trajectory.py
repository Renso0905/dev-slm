"""Transient candidates and next-token supervision for the BACA v4.1.6 reader."""

import torch
from torch import nn
from torch.nn import functional as F


class PassSelector(nn.Module):
    """Score candidates by their supporting predicate, evidence strength and binding state."""

    def __init__(self):
        super().__init__()
        self.goal = nn.Linear(32, 32, bias=False)
        self.state = nn.Linear(32, 32, bias=False)
        nn.init.eye_(self.goal.weight)
        self.control = None

    def forward(self, passes, walk, memory, ids, embedding, mask, *, progress=None):
        b, length, depth, features = passes.shape
        chunks = memory.n_chunks
        width = memory.chunk_size if chunks > 1 else length
        extra = width * chunks - length
        packed = F.pad(passes.float(), (0, 0, 0, 0, 0, extra)).reshape(b * chunks, width, depth, features)
        states, paths = packed.split((32, features - 32), -1)
        if self.control is not None:
            if self.training or self.control not in ("first", "last", "hard"):
                raise ValueError("Expected a frozen readout control")
        if self.control in ("first", "last"):
            return passes[:, :, -1 if self.control == "first" else 0, 32:]

        within, source, end, inside = walk.roles(memory)
        src = memory.sources.ids
        query = ids.repeat_interleave(chunks, 0)
        history = query.size(1)
        if mask is None:
            visible = torch.ones(length, history, device=ids.device, dtype=torch.bool).tril(history - length)
            visible = visible.expand(b, -1, -1)
        else:
            visible = (mask[:, 0] == 0).expand(b, length, history)
        visible = F.pad(visible, (0, 0, 0, extra)).reshape(b * chunks, width, history)

        # Remove less informative modifiers shared by several predicates. Attend
        # to the most recent distinctive cue, with no English IDs or hop indices.
        match = query[:, :, None] == src[:, None]
        same = src[:, :, None] == src[:, None]
        freq = (same & inside[:, None]).sum(-1)
        phrase = within & inside[:, None]
        rare = freq[:, None].masked_fill(~phrase, src.size(1) + 1).amin(-1, keepdim=True)
        focus = phrase & (freq[:, None] == rare)
        weight = F.normalize(focus.float(), p=1, dim=-1)
        tokens = F.rms_norm(embedding(src).float(), (64,), eps=1e-5)
        words = F.rms_norm(embedding(query).float(), (64,), eps=1e-5)
        relations = F.normalize(weight @ walk.term(tokens), dim=-1)
        cue = (match & focus.any(1)[:, None]).any(-1)
        pos = torch.arange(history, device=ids.device).float()
        live = visible & cue[:, None]
        recency = (2 * pos).expand_as(live).masked_fill(~live, -1e9).softmax(-1) * live
        goal = F.normalize(self.goal(recency @ walk.term(words)), dim=-1)

        # Direct training often repeats the same endpoint at every depth.
        # Add one alternative by cycling to the next endpoint in record order.
        # This uses only the visible record structure and no completion labels.
        if self.training:
            rank = end.long().cumsum(-1)
            count = end.sum(-1, keepdim=True).clamp_min(1)
            following = (rank % count + 1)[:, :, None] == rank[:, None]
            shift = following & end[:, :, None] & end[:, None]
            alternate = paths[:, :, -1].detach() @ shift.float()
            paths = torch.cat((paths, alternate.unsqueeze(2)), dim=2)
            states = torch.cat((states, (alternate @ memory.evidence.values).tanh().unsqueeze(2)), dim=2)

        key = F.normalize(paths @ relations[:, None] + 0.1 * self.state(states), dim=-1)
        scores = 8 * (key * goal[:, :, None]).sum(-1)
        if hasattr(walk, "codes"):
            # Unmatched words can inform the choice even without a lexical cue.
            affinities = walk.affinities(tokens, words, weight)
            relevance = (visible.float() @ affinities.relu()) / visible.sum(-1, keepdim=True).clamp_min(1).sqrt()
            scores = scores + 3 * (paths * relevance[:, :, None]).sum(-1)
        if hasattr(walk, "context_profiles"):
            # A class cue can distinguish endpoints even with the same last verb.
            category = walk.context_profiles.matches(query, src, visible, end, first=True)
            scores = scores + 24 * (paths * category[:, :, None]).sum(-1)
        if hasattr(walk, "stories"):
            affinity = walk.stories.category(query, src, visible, source, end)
            similarity = (paths * affinity[:, :, None]).sum(-1)
            top = similarity.amax(-1, keepdim=True)
            # Only promote paths that are clearly better supported than the
            # competing candidate. Abstain on weak or ambiguous similarities.
            scores = scores + 20 * ((top > 0.25) & (top - similarity < 0.1)).float()
        support = paths.square().sum(-1)
        scores = scores + support.clamp_min(1e-12).log()
        # Revisiting a state must not create extra votes for the same pointer.
        if self.control == "hard":
            best = scores.argmax(-1, keepdim=True).unsqueeze(-1)
            chosen = paths.gather(2, best.expand_as(paths[:, :, :1])).squeeze(2)
        else:
            same_path = (paths.unsqueeze(3) == paths.unsqueeze(2)).all(-1)
            scores = scores - same_path.sum(-1).float().log()
            chosen = (scores.softmax(-1).unsqueeze(-1) * paths).sum(2)
        active = (visible.float() @ (match & source[:, None]).float()).sum(-1) > 0
        selected = torch.where(active[..., None], chosen, paths[:, :, 0])
        if progress is not None:
            selected = progress.select(selected, paths)
        return selected.reshape(b, -1, src.size(1))[:, :length]


def dual_objective(probabilities, targets):
    """Average the next-token loss at the best and the lowest-entropy pass."""
    logp = probabilities.clamp_min(1e-30).log()
    loss = -logp.gather(-1, targets[:, None, None].expand(-1, logp.size(1), 1)).squeeze(-1)
    entropy = -(probabilities * logp).sum(-1)
    certain = loss.gather(1, entropy.argmin(1, keepdim=True))
    return (loss.min(1).values.mean() + certain.mean()) / 2


def dual_pass_loss(pointer, hidden, paths, labels, memory, embedder):
    """C only. Marginalize all first-token emissions, including duplicated IDs and spans."""
    with torch.autocast(hidden.device.type, enabled=False):
        b, length, depth, _ = paths.shape
        width = memory.chunk_size if memory.n_chunks > 1 else length
        route, token, span = [], [], []
        for i, start in enumerate(range(0, length, width)):
            src = memory.sources.select(slice(i, None, memory.n_chunks))
            h = hidden[:, start : start + width].float()
            bias = pointer.path_gate(h).sigmoid().unsqueeze(2) * (paths[:, start : start + width] + 1e-6).log()
            inputs = torch.cat((h.unsqueeze(2).expand(-1, -1, depth, -1), bias), -1).flatten(1, 2)
            r, t, s = pointer.scores(inputs, src)
            route.append(r.exp().reshape(b, -1, depth, 3))
            token.append(t.exp().reshape(b, -1, depth, t.size(-1)))
            span.append(s.exp().sum(-1).reshape(b, -1, depth, t.size(-1)))
        valid = labels != -100
        if not valid.any():
            return hidden.sum() * 0
        r = torch.cat(route, 1)[valid]
        copy = r[..., 1:2] * torch.cat(token, 1)[valid] + r[..., 2:] * torch.cat(span, 1)[valid]
        pool = valid.nonzero()
        ids = memory.sources.ids[pool[:, 0] * memory.n_chunks + pool[:, 1] // width]
        gen = embedder.project_logits(hidden[valid].float()).float().softmax(-1)
        mass = r[..., :1] * gen[:, None]
        mass = mass.scatter_add(-1, ids[:, None].expand_as(copy), copy)
        return dual_objective(mass, labels[valid])
