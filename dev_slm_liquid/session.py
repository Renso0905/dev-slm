"""Scoped visible-record journal. No model answer, draft or alternative is a write."""

import re
from copy import copy
from dataclasses import dataclass, replace

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Read, Scope, tokenizer_id
from dev_slm_readout.reader import LibraryReader

from .binding import V4
from .contexts import Bank
from .copy_path import CopyPath, PathLibraryReader
from .relational import V3, rank_adjustment, routed_read
from .scan import cue_key, evidence, pool
from .stream import ObservationText, Reading


@dataclass(frozen=True)
class Record:
    scope: Scope
    uid: str
    source: str
    revision: int
    reading: Reading | ObservationText


class Session:
    def __init__(self, model, tok, scope, *, loops=4, calibration=None, policy=True, fork_b=None, copy_path=None):
        if model.training or scope.split != "development" or not scope.session or loops not in (4, 8, 12):
            raise ValueError("Use a frozen development session")
        self.model, self.tok, self.scope, self.loops = model, tok, scope, loops
        self.identity = (_fingerprint(model), tokenizer_id(tok))
        self.policy = policy
        if fork_b is not None and type(fork_b) is not bool:
            raise ValueError("Expected a boolean Fork B option")
        supports_library = not isinstance(model.design, V3) or model.design.variant == "D"
        self.fork_b = supports_library if fork_b is None else fork_b
        if copy_path is not None and not (
            isinstance(copy_path, CopyPath) and isinstance(model.design, V4) and self.fork_b
        ):
            raise ValueError("CopyPath requires BACA v4 and Fork B")
        self.copy_path = copy_path
        if self.fork_b and not supports_library:
            raise ValueError("Joint v3 sessions require variant D")
        self.bank = Bank(scope, calibration=calibration or model.calibration)
        self.journal = ()
        self.invalid = set()
        self.used = set()
        self.live = {}
        self.generation = 0
        self.library_revision = None

    def _check(self, scope):
        if scope != self.scope or self.model.training:
            raise ValueError("Incompatible session")
        if self.identity != (_fingerprint(self.model), tokenizer_id(self.tok)):
            self.clear()
            raise ValueError("Model or tokenizer changed. Create an empty session")

    def clear(self):
        self.bank = Bank(self.scope, calibration=self.bank.calibration)
        self.journal = ()
        self.live = {}
        self.generation += 1

    @torch.no_grad()
    def _advance(self, bank, record):
        ids, e = record.reading.encode(self.tok, record.uid)
        e = replace(e, source=record.source, revision=record.revision)
        cell = self.model.cell
        if cell is None:
            return
        device = cell.P.weight.device
        tokens = torch.tensor(ids, device=device)
        features = self.model.forward_prelude_hidden(tokens[None]).float()[0]
        cue = tuple(ids[: e.cue_end])
        if cell.design:
            features = features[tokens >= 16]
            cue = tuple(i for i in cue if i >= 16)
        key = cue_key(self.model, cue) if cell.arm == "BACA" else None
        if cell.arm == "BACA":
            bank.observe(cell, evidence(cell, e, features, cue, key))
        else:
            x = pool(cell, features, key)
            if bank.current is None:
                bank._open(x)
            bank.slots[bank.active] = replace(bank.current, h=cell(x, bank.current.h).h)
            bank.cursor += 1

    def _rebuild(self, journal):
        bank = Bank(self.scope, calibration=self.bank.calibration)
        for record in journal:
            self._advance(bank, record)
        return bank

    def observe_text(self, scope, uid, text, *, source="observations", revision=1, categories=()):
        if self.model.design is None:
            raise ValueError("Text ingestion requires version 2")
        self.observe(Record(scope, uid, source, revision, ObservationText(text, tuple(categories))))

    def observe(self, record):
        self._check(record.scope)
        if (
            not record.uid
            or record.uid in self.used
            or record.source in self.invalid
            or not record.source
            or record.revision < self.live.get(record.source, 1)
        ):
            raise ValueError("Duplicate, revoked or stale record")
        revision = self.live.get(record.source)
        journal = self.journal
        if revision is not None and record.revision > revision:
            journal = tuple(r for r in journal if r.source != record.source)
            candidate = self._rebuild(journal)
        else:
            candidate = self.bank.fork()
        self._advance(candidate, record)
        self.bank = candidate
        self.journal = (*journal, record)
        self.used.add(record.uid)
        self.live[record.source] = record.revision
        self.generation += 1

    def revoke(self, scope, source):
        self._check(scope)
        kept = tuple(r for r in self.journal if r.source != source)
        self.invalid.add(source)
        self.clear()
        self.bank = self._rebuild(kept)
        self.journal = kept
        self.live = {r.source: r.revision for r in kept}

    @torch.no_grad()
    def answer(self, scope, manager, prompt, *, options=(), cue="", max_ids=16, causal=False):
        self._check(scope)
        if not cue and self.model.design and (match := re.match(r"([\w-]+) panel\.", prompt)):
            cue = match[1]
        if cue and not prompt.startswith(cue + " "):
            raise ValueError("Cue must be a visible leading span")
        if self.fork_b:
            if self.library_revision is not None and self.library_revision != (manager, manager.revision):
                # A changed external catalog invalidates derived state only in a joint session.
                self.clear()
            self.library_revision = manager, manager.revision
        generation = self.generation
        view = copy(self.model)
        view._modules = self.model._modules.copy()
        view.core = copy(self.model.core)
        # LibraryReader uses the same call-local pointer features for ranking and generation.
        view.pointer_output = True
        selected = self.bank.active
        if view.arm == "BACA":
            ids = self.tok.encode(cue) if cue else ()
            if view.design:
                ids = [i for i in ids if i >= 16]
            selected, h = self.bank.read_prompt(
                cue_key(view, ids), tuple(ids), prompt, soft=bool(view.design and view.design.soft_read)
            )
        elif selected is not None:
            h = self.bank.slots[selected].h
        if selected is not None:
            view.frozen_h = h.detach()
        # One bounded pool for generation and ranking. Never put choices in the search query.
        if not self.fork_b:
            read = Read(scope, manager.revision, (), (), "disabled")
        elif isinstance(view.design, V3) and selected is not None:
            adjust = rank_adjustment(view, self.tok, prompt)
            read = routed_read(manager, scope, prompt, adjust)
        else:
            read = manager.read(scope, prompt, calls=4, budget=96)
        eligible = tuple(h for h in read.hits if h.record.uid not in self.invalid)
        if self.policy and selected is not None:
            refs = self.bank.slots[selected].sources
            eligible = tuple(sorted(eligible, key=lambda h: (h.record.uid, h.record.version) not in refs))
        read = replace(read, hits=eligible)
        reader = (
            LibraryReader(view, self.tok, loops=self.loops)
            if self.copy_path is None
            else PathLibraryReader(view, self.tok, loops=self.loops, copy_path=self.copy_path)
        )
        reader.use_prefix_lm = not causal
        free, trace = reader.respond(prompt, manager, read, max_ids=max_ids)
        scores = reader.rank(prompt, manager, read, options) if options else []
        if generation != self.generation or manager.revision != read.revision:
            raise ValueError("Observation or authorization changed during scoring")
        return dict(free=free, scores=scores, slot=selected, searches=len(read.searches), copy=trace)
