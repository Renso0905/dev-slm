"""Optional maximum-likelihood next-token profiles from controlled, standalone sentences."""

from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.train.development import digest

# This small distributional experiment deliberately supplies shared contexts.
# There are no evaluation prompts, observation triples or compositional labels.
VERBS = (
    (("has", "owns"), ("land", "property", "shares", "buildings")),
    (("saw", "noticed"), ("smoke", "movement", "footprints", "lightning")),
)
NOUNS = (
    (
        ("item", "object", "book", "map", "car", "ball", "box", "key"),
        ("fell down", "weighed more", "broke apart", "cost money"),
    ),
    (
        ("color", "shade", "red", "blue", "green", "gold", "black", "white"),
        ("faded quickly", "matched perfectly", "appeared brighter", "looked pale"),
    ),
)


def sentences(scrambled):
    # Cross all continuations in the control. Each word has the same frequency
    # and each word class gets the same total budget in both conditions.
    for frames, prefix in ((VERBS, "The farmer"), (NOUNS, "The")):
        for words, endings in frames:
            for word in words:
                for turn in range(2):
                    context = frames[turn][1] if scrambled else endings
                    for ending in context:
                        yield f"{prefix} {word} {ending}."


class ContextProfiles(nn.Module):
    """Use the distribution of the next token following each one- or two-piece word."""

    def __init__(self, tok, lines):
        super().__init__()
        counts = defaultdict(Counter)
        for line in lines:
            words = [tuple(tok.encode_word(word)) for word in line.removesuffix(".").split()]
            for word, following in zip(words, words[1:]):
                if 1 <= len(word) <= 2:
                    counts[word][following[0]] += 1
        vocabulary = sorted({w for c in counts.values() for w in c})
        keys = sorted(counts)
        if not keys:
            raise ValueError("Empty language exposure")
        self.register_buffer("keys", torch.tensor([(-1, *k) if len(k) == 1 else k for k in keys]))
        values = torch.tensor([[counts[k][w] for w in vocabulary] for k in keys], dtype=torch.float32)
        self.register_buffer("profiles", F.normalize(values, p=1, dim=1))

    def matches(self, query, source, visible, eligible, *, first=False):
        """Never use a hidden token, even as the first half of a multi-piece cue."""
        if self.training:
            raise ValueError("Frozen context probe only")
        left, right = self.keys.unbind(1)
        prior = F.pad(query[:, :-1], (1, 0), value=-1)
        single = right == query[..., None]
        pair = single & (left == prior[..., None]) & (left != -1)
        single = single & (left == -1)
        source_hits = (source[..., None] == right) & (left == -1)
        keys = F.normalize(source_hits.float() @ self.profiles, dim=-1)
        with torch.autocast(query.device.type, enabled=False):

            def similar(hits):
                value = F.normalize(hits.float() @ self.profiles, dim=-1)
                return (value @ keys.transpose(1, 2) >= 0.8) & eligible[:, None]

            simple, compound = similar(single), similar(pair)
            both = visible & F.pad(visible[..., :-1], (1, 0))
            # A learned alias must never broaden a literal predicate match.
            if not first:
                literal = ((query[:, :, None] == source[:, None]) & eligible[:, None]).any(-1)
                visible = visible & ~literal[:, None]
                both = both & ~literal[:, None]
            if first:
                # Read the earliest supported category, skipping visible entity names.
                distinct = ~(query[:, :, None] == source[:, None]).any(-1)
                possible = (visible & simple.any(-1)[:, None]) | (both & compound.any(-1)[:, None])
                possible = possible & distinct[:, None]
                chosen = possible & (possible.long().cumsum(-1) == 1)
                visible = visible & chosen
                both = both & chosen
            return (visible.float() @ simple.float() + both.float() @ compound.float()) > 0


def attach(model, tok, arm):
    """Fit and bind a read-only context table to an independent frozen instance."""
    if arm not in ("context", "scrambled") or model.training or model.cell.P.weight.device.type != "cpu":
        raise ValueError("Expected a frozen CPU context condition")
    lines = list(sentences(arm == "scrambled"))
    module = ContextProfiles(tok, lines).eval()
    slots = sum(t.numel() for t in module.buffers())
    if slots + model.counts()["inference_total"] >= 2_500_000:
        raise ValueError("Context table exceeds the study budget")
    model.cell.binding.walk.context_profiles = module
    return dict(
        sentences=len(lines),
        tokens=sum(len(tok.encode(line)) for line in lines),
        stream=digest(lines),
        table_entries=slots,
        profile_shape=list(module.profiles.shape),
    )
