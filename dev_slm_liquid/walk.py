"""Directed, label-free record walks. Each Core pass can traverse one supplied record."""

import torch
from torch import nn
from torch.nn import functional as F


class RelationWalk(nn.Module):
    """Represent a relation separately from the identities at either end of a record."""

    def __init__(self, *, aligned=True):
        super().__init__()
        self.term = nn.Linear(64, 32, bias=False)
        self.salience = nn.Linear(64, 1, bias=False)
        self.request = nn.Linear(32, 32, bias=False)
        if aligned:
            nn.init.eye_(self.request.weight)
        self.control = None
        self.specific = False

    def enable_codes(self):
        # A shared nonlinear bottleneck for both observed phrases and free query words.
        self.codes = nn.Sequential(nn.Linear(64, 32, bias=False), nn.SiLU(), nn.Linear(32, 16, bias=False))

    def affinities(self, tokens, words, weights):
        relation = F.normalize(weights @ self.codes(tokens), dim=-1)
        return F.normalize(self.codes(words), dim=-1) @ relation.transpose(1, 2)

    @staticmethod
    def roles(memory):
        # Structural prior for short directed records. Ignore common framing tokens,
        # then bind the outer two identities and pool only the intervening phrase.
        valid = memory.evidence.valid
        ids = memory.sources.ids
        ep = memory.chunk_tok_ep_idx
        fact = memory.sources.origins[..., 1]
        same = (ep[:, :, None] == ep[:, None, :]) & (fact[:, :, None] == fact[:, None, :])
        within = same & valid[:, :, None] & valid[:, None, :]
        first = valid & ~within.tril(-1).any(-1)
        last = valid & ~within.triu(1).any(-1)
        different = ids[:, :, None] != ids[:, None, :]
        common_first = first & ~(different & first[:, None]).any(-1)
        common_last = last & ~(different & last[:, None]).any(-1)
        content = valid & ~common_first & ~common_last
        before = (within.tril(-1) & content[:, None]).sum(-1)
        after = (within.triu(1) & content[:, None]).sum(-1)
        source = content & (before == 0) & (after >= 2)
        end = content & (after == 0) & (before >= 2)
        inside = content & (before > 0) & (after > 0)
        return within, source, end, inside

    def forward(self, memory, ids, embedding, length, mask, previous, fallback, progress=None, step=0):
        if self.control is not None and (self.training or self.control not in ("flat", "stop", "off", "specific")):
            raise ValueError("Expected a frozen walk control")
        if self.control == "off":
            return fallback
        b, history = ids.shape
        chunks = memory.n_chunks
        width = memory.chunk_size if chunks > 1 else length
        if mask is None:
            visible = torch.ones(length, history, device=ids.device, dtype=torch.bool).tril(history - length)
            visible = visible.expand(b, -1, -1)
        else:
            visible = (mask[:, 0] == 0).expand(b, length, history)
        visible = F.pad(visible, (0, 0, 0, chunks * width - length)).reshape(b * chunks, width, history)
        within, source, end, inside = self.roles(memory)
        src = memory.sources
        tokens = F.rms_norm(embedding(src.ids).float(), (64,), eps=1e-5)
        terms = self.term(tokens)
        # A token may contribute to query and record, but never from a future position.
        match = ids.repeat_interleave(chunks, 0)[:, :, None] == src.ids[:, None, :]
        seen = (visible.float() @ match.float()) > 0
        if hasattr(self, "context_profiles"):
            # Context can extend predicate recognition, never subject identity.
            seen = seen | self.context_profiles.matches(ids.repeat_interleave(chunks, 0), src.ids, visible, inside)
        phrase = within & inside[:, None]
        weights = self.salience(tokens).transpose(1, 2).masked_fill(~phrase, -1e9).softmax(-1) * phrase
        relation = F.normalize(weights @ terms, dim=-1)
        # Count each visible relation term once regardless of how often it occurs.
        equal = src.ids[:, :, None] == src.ids[:, None, :]
        frequency = (equal & inside[:, None]).sum(-1).clamp_min(1)
        query = (seen & inside[:, None]).float() / frequency[:, None]
        intent = F.normalize(self.request(query @ terms), dim=-1)
        logits = 12 * (intent @ relation.transpose(1, 2))
        if hasattr(self, "codes"):
            # Pool over every visible word, including words absent from the records.
            words = F.rms_norm(embedding(ids).float(), (64,), eps=1e-5).repeat_interleave(chunks, 0)
            sim = self.affinities(tokens, words, weights)
            logits = logits + 6 * (visible.float() @ sim.relu()) / visible.sum(-1, keepdim=True).clamp_min(1).sqrt()
        if self.specific or self.control == "specific":
            count = frequency[:, None].expand_as(phrase)
            rarest = count.masked_fill(~phrase, count.size(-1) + 1).amin(-1, keepdim=True)
            phrase = phrase & (count == rarest)
        if hasattr(self, "stories") and not hasattr(self, "predicates"):
            aliases = self.stories.aliases(ids.repeat_interleave(chunks, 0), src.ids, visible, source, phrase, seen)
            seen = seen | aliases
        requested = (seen.float() @ phrase.float().transpose(1, 2)) > 0
        if self.specific:
            # Give exact, informative terms priority over arbitrary learned
            # similarities, including at a branch on the first hop.
            logits = logits + 12 * requested.float()
        if self.control == "flat":
            logits = torch.zeros_like(logits)
        anchor = seen & source[:, None]
        active = anchor.any(-1, keepdim=True)
        edges = (within & source[:, :, None] & end[:, None, :]).float()
        if previous is None:
            if hasattr(self, "predicates"):
                # A whole-word match takes precedence over partial BPE overlaps.
                # Restrict the intervention to the first step and visible anchors.
                preferred = self.predicates(
                    ids.repeat_interleave(chunks, 0),
                    src.ids,
                    visible,
                    source,
                    within,
                    stories=getattr(self, "stories", None),
                )
                preferred = preferred & anchor
                logits = logits + preferred.float() * 12
            starts = logits.masked_fill(~anchor, -1e9).softmax(-1) * anchor
            target = starts @ edges
        elif self.control == "stop":
            target = previous
        else:
            # A further hop requires a visible cue for the outgoing relation. Send
            # mass only from a reached endpoint to a matching source. Endpoints
            # without a continuation keep their mass, even on later passes.
            allowed = requested & source[:, None]
            if progress is not None:
                allowed = progress.restrict(allowed, step)
            strength = logits.exp() * allowed
            links = memory.evidence.links
            total = strength @ links.transpose(1, 2)
            moving = torch.where(total > 0, previous / total.clamp_min(1e-12), 0)
            incoming = (moving @ links) * strength
            target = previous.masked_fill(total > 0, 0) + incoming @ edges
        return torch.where(active, target, fallback)
