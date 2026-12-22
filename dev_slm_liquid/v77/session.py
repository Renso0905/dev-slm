"""One scoped snapshot per reply. A clarification or abstention returns a decision to the caller."""

from dataclasses import dataclass, replace
from weakref import WeakKeyDictionary

import torch

from dev_slm.memory.library import tokenizer_id
from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v7.session import BACKEND, Reply, commit
from dev_slm_liquid.v75.memory import Memory

from .decoder import accepts
from .program import question as clarify
from .spec import Options

_sessions = WeakKeyDictionary()


def memory_for(library):
    return _sessions.setdefault(library, Memory())


@dataclass
class Response(Reply):
    action: str
    verified: bool
    reason: str
    proposed: tuple
    sufficient: bool
    request: str


@torch.no_grad()
def generate(
    model, library, scope, prompt, *, steps=8, options=Options(adaptive=True), expected_version=None, memory=None
):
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
        cache = model(
            x, boundary, book, options, cache=cache, tokenizer=library.tok, memory=memory or memory_for(library)
        )
        if cache.action != "answer" or (options.explain and not cache.proof):
            break
        seq, support = model.decoder.choose(model, cache, steps - len(out))
        out.extend(seq)
        ids.extend(seq)
        sources.extend([support] * len(seq))
        if accepts(cache, library.tok, out):
            break
        if (
            not (cache.proof and options.generate_conclusions)
            and (options.grounded or cache.emission is not None)
            and (len(out) >= len(cache.support.tokens) or tuple(out) != cache.support.tokens[: len(out)])
        ):
            break
        if seq[-1] == library.tok.eos_id:
            break
    if library.revision != book.revision:
        raise ValueError("Library changed during decode")
    proposed = tuple(out)
    verified = accepts(cache, library.tok, out)
    action = "abstain" if options.explain and not cache.proof and cache.action == "answer" else cache.action
    reason = cache.support.reason
    if verified:
        sources = [cache.support.sources] * len(out)
    elif out:
        reason = "answer does not match supported endpoint" if cache.support.sufficient else reason
        if options.grounded or cache.emission is not None:
            out, sources, action = [], [], "abstain"
    question = ""
    if not verified and cache.need:
        if cache.support.reason in ("ambiguous evidence", "unconfirmed evidence"):
            question = f"Which value is current for {cache.need}?"
        else:
            question = clarify(cache.need)
    elif not verified and action == "clarify" and reason in ("ambiguous evidence", "unconfirmed evidence"):
        question = f"Which record should I use for '{prompt.strip()}'?"
    return Response(
        out, sources, cache.trace, book.version, action, verified, reason, proposed, cache.support.sufficient, question
    )


class Stream:
    """Buffer incomplete text outside the library. Only finish publishes."""

    def __init__(self, library, scope, record):
        if record.collection != "episodic" or record.text or record.access not in scope.grants:
            raise ValueError("Expected an empty authorized observation")
        self.library, self.scope, self.record = library, scope, record
        self.text = ""
        self.version = Book.visible(library, scope).version
        self.closed = False

    def check(self):
        if self.closed or Book.visible(self.library, self.scope).version != self.version:
            raise ValueError("Closed or stale observation")

    def feed(self, chunk):
        self.check()
        if not chunk or len(self.library.tok.encode(self.text + chunk)) > 256:
            raise ValueError("Invalid event fragment")
        self.text += chunk

    def preview(self, model, *, options=Options(grounded=True)):
        self.check()
        if not self.text.strip():
            raise ValueError("No visible cue")
        return generate(
            model, self.library, self.scope, self.text, options=options, expected_version=self.version, memory=Memory()
        )

    def finish(self):
        self.check()
        if not self.text.strip() or self.text.strip().endswith("|"):
            raise ValueError("Incomplete event")
        commit(self.library, self.scope, [replace(self.record, text=self.text)])
        self.closed = True

    def cancel(self):
        self.closed = True
        self.text = ""
