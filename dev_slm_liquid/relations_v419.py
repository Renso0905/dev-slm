"""Fit predicate prototypes to the frozen story vocabulary, independent of evaluation worlds."""

import torch
from torch import nn
from torch.nn import functional as F

from .language_v418 import WIDTH
from .semantics import packed

# English morphology prior only. No cross-lemma equivalences or relation labels.
IRREGULAR = {
    "become": "became",
    "begin": "began",
    "break": "broke",
    "bring": "brought",
    "build": "built",
    "buy": "bought",
    "catch": "caught",
    "choose": "chose",
    "come": "came",
    "cut": "cut",
    "do": "did",
    "draw": "drew",
    "drink": "drank",
    "drive": "drove",
    "eat": "ate",
    "fall": "fell",
    "feel": "felt",
    "find": "found",
    "fly": "flew",
    "forget": "forgot",
    "get": "got",
    "give": "gave",
    "go": "went",
    "grow": "grew",
    "have": "had",
    "hear": "heard",
    "hide": "hid",
    "hit": "hit",
    "hold": "held",
    "hurt": "hurt",
    "keep": "kept",
    "know": "knew",
    "leave": "left",
    "lend": "lent",
    "let": "let",
    "lose": "lost",
    "make": "made",
    "meet": "met",
    "pay": "paid",
    "put": "put",
    "read": "read",
    "ride": "rode",
    "ring": "rang",
    "run": "ran",
    "say": "said",
    "see": "saw",
    "sell": "sold",
    "send": "sent",
    "set": "set",
    "show": "showed",
    "sing": "sang",
    "sit": "sat",
    "sleep": "slept",
    "speak": "spoke",
    "spend": "spent",
    "stand": "stood",
    "swim": "swam",
    "take": "took",
    "teach": "taught",
    "tell": "told",
    "think": "thought",
    "throw": "threw",
    "wear": "wore",
    "win": "won",
    "write": "wrote",
}


def inflections(base, vocab):
    consonant_y = base.endswith("y") and base[-2] not in "aeiou"
    if consonant_y:
        present, past = base[:-1] + "ies", base[:-1] + "ied"
    else:
        present = base + ("es" if base.endswith(("s", "ch", "sh", "x", "z", "o")) else "s")
        past = base + ("d" if base.endswith("e") else "ed")
        if past not in vocab and base[-1] not in "aeiou":
            past = base + base[-1] + "ed"
    return base, "has" if base == "have" else present, IRREGULAR.get(base, past)


def fit(tok, language):
    """Least-squares centers over attested forms. Only morphology links surface strings."""
    if tok.vocab_size != 8192:
        raise ValueError("Expected V8K tokenizer")
    keys, vectors = language["keys"], language["vectors"]
    words = [tok.decode([i for i in row if i]).strip() for row in keys.tolist()]
    vocab = {w: i for i, w in enumerate(words) if w.isascii() and w.isalpha() and w.islower()}
    groups = []
    for base in sorted(vocab):
        if len(base) < 3 and base not in IRREGULAR:
            continue
        forms = set(inflections(base, vocab))
        found = sorted(forms.intersection(vocab))
        if len(found) < 2 or (base not in IRREGULAR and len(found) != 3):
            continue
        groups.append([vocab[w] for w in found])
    counts = torch.bincount(torch.tensor([i for group in groups for i in group], dtype=torch.long), minlength=len(keys))
    centers, indices, families = [], [], []
    for group in groups:
        unique = [i for i in group if counts[i] == 1]
        if len(unique) < 2:
            continue
        centers.append(vectors[unique].mean(0))
        indices.extend(unique)
        families.extend([len(centers)] * len(unique))
    if not centers:
        raise ValueError("No predicate families")
    index, order = packed(keys[indices]).sort()
    # A continuation piece has no onset marker. Nonletters and control tokens terminate a word.
    continuation = torch.tensor([bool((tok.id_to_token(i) or "").isalpha()) for i in range(tok.vocab_size)])
    return dict(
        index=index,
        families=torch.tensor(families)[order],
        centers=F.normalize(torch.stack(centers), dim=-1),
        continuation=continuation,
    )


class PredicateReader(nn.Module):
    """Compare complete visible words immediately after an anchored entity."""

    def __init__(self, index, families, centers, continuation):
        super().__init__()
        if (
            index.ndim != 1
            or not len(index)
            or index.dtype != torch.long
            or index[0] <= 0
            or not (index[1:] > index[:-1]).all()
            or families.shape != index.shape
            or families.dtype != torch.long
            or families.min() < 1
            or families.max() != len(centers)
            or centers.shape != (len(centers), WIDTH)
            or centers.dtype != torch.float32
            or not centers.isfinite().all()
            or continuation.shape != (8192,)
            or continuation.dtype != torch.bool
        ):
            raise ValueError("Invalid predicate table")
        self.register_buffer("index", index)
        self.register_buffer("families", families)
        self.register_buffer("centers", centers)
        self.register_buffer("continuation", continuation)

    def words(self, ids, starts, visible):
        # Require a visible word boundary. Never use a suffix through a gap or accept
        # a known prefix of an unknown word. The final register also closes a word.
        key = torch.zeros_like(starts)
        complete = torch.zeros_like(starts, dtype=torch.bool)
        live = ~complete
        for offset in range(5):
            pos = starts + offset
            at = pos.clamp_max(ids.size(1) - 1)
            piece = ids.gather(1, at)
            live = live & (pos < ids.size(1)) & visible.gather(2, at.unsqueeze(-1)).squeeze(-1)
            if offset:
                more = self.continuation[piece]
                complete = complete | (live & ~more)
                live = live & more
            if offset < 4:
                key = torch.where(live, key * 8192 + piece, key)
        return key.masked_fill(~complete, 0)

    def lookup(self, keys):
        at = torch.searchsorted(self.index, keys.contiguous()).clamp_max(len(self.index) - 1)
        return self.centers[self.families[at] - 1] * (self.index[at] == keys).unsqueeze(-1)

    def similarities(self, query, record, anchor, src, stories):
        return self.lookup(query) @ self.lookup(record).transpose(1, 2)

    def forward(self, ids, src, visible, source, within, *, stories=None):
        # Restrict matches to outgoing records of the first visibly mentioned entity.
        matches = (ids[:, :, None] == src[:, None]) & source[:, None]
        mentioned = visible & matches.any(-1)[:, None]
        first = mentioned.int().argmax(-1)
        anchor = ids.gather(1, first)
        allowed = (anchor[:, :, None] == src[:, None]) & source[:, None] & mentioned.any(-1, keepdim=True)
        query = self.words(ids, first + 1, visible)
        starts = torch.arange(1, src.size(1) + 1, device=src.device).expand_as(src)
        record = self.words(src, starts, within)
        literal = (query[:, :, None] == record[:, None]) & (query[:, :, None] != 0) & allowed
        scores = self.similarities(query, record, anchor, src, stories).masked_fill(~allowed, -2)
        top = scores.amax(-1, keepdim=True)
        best = (scores == top) & allowed
        runner = scores.masked_fill(best, -2).amax(-1, keepdim=True)
        confident = best & (top > 0.25) & (top - runner > 0.05) & (best.sum(-1, keepdim=True) == 1)
        return torch.where(literal.any(-1, keepdim=True), literal, confident)
