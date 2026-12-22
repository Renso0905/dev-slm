"""One scoped snapshot per reply. A clarification or abstention returns a decision to the caller."""

from dataclasses import dataclass

import torch

from dev_slm.memory.library import tokenizer_id
from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v7.session import BACKEND, Reply

from .spec import Options


@dataclass
class Response(Reply):
    action: str
    verified: bool
    reason: str


@torch.no_grad()
def generate(model, library, scope, prompt, *, steps=8, options=Options(adaptive=True), expected_version=None):
    if model.training or steps < 1 or options.final_only:
        raise ValueError("Generation requires eval mode and a non-diagnostic policy")
    if model.spec.vocab != library.tok.vocab_size or (
        model.spec.vocab == 8192 and tokenizer_id(library.tok) != BACKEND
    ):
        raise ValueError("Model and library tokenizer mismatch")
    book = Book.visible(library, scope)
    if expected_version is not None and expected_version != book.version:
        raise ValueError("Library snapshot changed")
    ids = library.tok.encode(prompt, add_bos=True)
    if len(ids) + steps - 1 > 1024:
        raise ValueError("Decode exceeds live context")
    boundary = len(ids) - 1
    cache = None
    out, sources = [], []
    while len(out) < steps:
        if library.revision != book.revision:
            raise ValueError("Library changed before decode")
        x = torch.tensor(ids, device=model.initial.device)
        cache = model(x, boundary, book, options, cache=cache, tokenizer=library.tok)
        if cache.action != "answer":
            break
        seq, support = model.decoder.choose(model, cache, steps - len(out))
        out.extend(seq)
        ids.extend(seq)
        sources.extend([support] * len(seq))
        if options.grounded and (
            len(out) >= len(cache.support.tokens) or tuple(out) != cache.support.tokens[: len(out)]
        ):
            break
        if seq[-1] == library.tok.eos_id:
            break
    if library.revision != book.revision:
        raise ValueError("Library changed during decode")
    verified = cache.support.accepts(out)
    action = cache.action
    reason = cache.support.reason
    if verified:
        sources = [cache.support.sources] * len(out)
    elif out:
        reason = "answer does not match supported endpoint" if cache.support.sufficient else reason
        if options.grounded:
            out, sources, action = [], [], "abstain"
    return Response(out, sources, cache.trace, book.version, action, verified, reason)
