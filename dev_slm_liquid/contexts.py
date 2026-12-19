"""One transient bank per scope. All transitions are speculative until published by the caller."""

from copy import copy
from dataclasses import dataclass, field, replace
from math import isfinite, log
from random import Random

import torch
from torch.nn import functional as F

from dev_slm.memory.library import Scope
from dev_slm.train.development import seed

from .liquid import Trace

CODEBOOK = "walsh32-v1"
CODES = torch.tensor([[(-1.0) ** ((i & j).bit_count()) for j in range(32)] for i in range(8)]) / 32**0.5


@dataclass(frozen=True)
class Event:
    """Offsets refer to visible input IDs, never next-token targets. Cue is an initial subspan."""

    uid: str
    start: int
    end: int
    cue_end: int = 0
    object: str = ""
    action: str = ""
    kind: str = ""
    outcome: bool | None = None
    source: str = "log"
    revision: int = 1
    dt: float = 1.0
    instruction: bool = False
    correction: bool = False

    def __post_init__(self):
        if (
            not self.uid
            or not self.source
            or self.revision < 1
            or not 0 <= self.start < self.end
            or self.cue_end
            and not self.start < self.cue_end <= self.end
            or not isfinite(self.dt)
            or self.dt < 0
            or self.outcome is not None
            and (type(self.outcome) is not bool or not all(self.key))
        ):
            raise ValueError("Malformed observation")

    @property
    def key(self):
        return self.object, self.action, self.kind


@dataclass(frozen=True)
class History:
    s: int = 0
    f: int = 0

    @property
    def n(self):
        return self.s + self.f

    def probability(self, y):
        return (1 + (self.s if y else self.f)) / (2 + self.n)

    def add(self, y):
        return History(self.s + int(y), self.f + int(not y))


@dataclass(frozen=True)
class Evidence:
    event: Event
    x: torch.Tensor
    cue: tuple
    key: torch.Tensor | None


@dataclass
class Slot:
    h: torch.Tensor
    trace: Trace
    prototype: torch.Tensor | None = None
    signature: tuple = ()
    counts: dict = field(default_factory=dict)
    last: int = 0
    sources: tuple = ()


@dataclass
class Probe:
    key: tuple
    pending: tuple
    score: float
    n: int = 1


class Bank:
    def __init__(self, scope: Scope, *, calibration=None, permutation=0, intervention=None):
        self.scope = scope
        self.order = list(range(8))
        Random(seed(CODEBOOK, scope.world, permutation)).shuffle(self.order)
        self.slots = {}
        self.active = None
        self.calibration = calibration
        self.intervention = intervention
        self.cursor = 0
        self.seen = set()
        self.revisions = {}
        self.probe = None
        self.tentative = None
        self.last_key = None
        self.evidence = 0.0
        self.decisions = []
        self.evictions = 0
        self.unresolved = set()

    def fork(self):
        # Slots, counts, traces and pending buffers are replaced, never changed in place.
        other = copy(self)
        for name in ("slots", "seen", "revisions", "decisions", "unresolved"):
            setattr(other, name, getattr(self, name).copy())
        return other

    @property
    def current(self):
        return self.slots.get(self.active)

    def _open(self, x):
        if len(self.slots) == 8:
            victim = min((i for i in self.slots if i != self.active), key=lambda i: self.slots[i].last)
            del self.slots[victim]
            self.evictions += 1
        self.active = next(i for i in self.order if i not in self.slots)
        h = x.new_zeros(32, dtype=torch.float32)
        self.slots[self.active] = Slot(h, Trace(h, h))
        self.last_key, self.evidence = None, 0.0

    def match(self, key):
        if key is None:
            return self.active, False
        scores = []
        for i, s in self.slots.items():
            if s.prototype is not None:
                sim = float(s.prototype @ key)
                scores.append((sim + 0.1 * (i == self.active), sim, i))
        scores.sort(reverse=True)
        if not scores:
            return self.active, False
        best, raw, i = scores[0]
        if raw >= 0.8 and (len(scores) == 1 or best - scores[1][0] >= 0.15):
            return i, False
        return self.active, True

    def _apply(self, cell, item, *, bypass=False, ambiguous=False):
        s, e = self.current, item.event
        hist = s.counts.get(e.key, History())
        sig = item.cue, e.key
        changed = sig != s.signature or e.correction
        empty = torch.zeros_like(s.h)
        trace = Trace(empty, empty) if changed else s.trace
        qualified = (
            not (changed or bypass or ambiguous or e.instruction)
            and e.outcome is not None
            and hist.n >= 8
            and hist.probability(e.outcome) >= 0.8
        )
        step = cell(
            item.x,
            s.h,
            code=CODES[self.active].to(s.h.device),
            dt=e.dt,
            trace=trace,
            qualified=qualified,
            calibration=self.calibration,
            intervention=self.intervention,
        )
        counts = s.counts.copy()
        if e.outcome is not None:
            counts.pop(e.key, None)
            counts[e.key] = (History() if e.correction else hist).add(e.outcome)
        prototype = s.prototype
        if item.key is not None and not ambiguous:
            prototype = item.key if prototype is None else F.normalize(0.9 * prototype + 0.1 * item.key, dim=0)
        refs = tuple(dict.fromkeys((*s.sources, (e.source, e.revision))))[-64:]
        self.slots[self.active] = Slot(step.h, step.trace, prototype, sig, counts, self.cursor, refs)
        while sum(len(slot.counts) for slot in self.slots.values()) > 128:
            i = min((i for i, s in self.slots.items() if s.counts), key=lambda i: self.slots[i].last)
            self.slots[i] = replace(self.slots[i], counts=dict(list(self.slots[i].counts.items())[1:]))
        return step

    def _resolve(self, cell, decision):
        pending = self.probe.pending
        if decision == "split":
            # Compare the same visible outcomes against sufficiently sampled alternatives.
            fits = []
            for i, s in self.slots.items():
                hist = s.counts.get(self.probe.key, History())
                if i == self.active or hist.n < 8:
                    continue
                score = sum(
                    log(2 * hist.probability(o.event.outcome))
                    for o in pending
                    if o.event.key == self.probe.key and o.event.outcome is not None
                )
                if score > 0:
                    fits.append((score, i))
            fits.sort(reverse=True)
            if fits and (len(fits) == 1 or fits[0][0] - fits[1][0] > 0.15):
                self.active = fits[0][1]
                decision = "reuse"
            elif fits:
                decision = "uncertain"
            else:
                self._open(pending[0].x)
        self.probe, self.last_key, self.evidence = None, None, 0.0
        if decision == "uncertain":
            self.unresolved.update(item.event.uid for item in pending)
        else:
            for item in pending:
                self._apply(cell, item, bypass=True, ambiguous=decision == "false_alarm")
        return decision

    def observe(self, cell, item):
        e = item.event
        if e.uid in self.seen or self.revisions.get(e.source, e.revision) != e.revision:
            raise ValueError("Duplicate event or stale source")
        self.seen.add(e.uid)
        self.revisions[e.source] = e.revision
        self.cursor += 1
        decision = "keep"
        if self.current is None:
            self._open(item.x)
            decision = "open"
        if e.correction and self.probe:
            self._resolve(cell, "uncertain")
        i, ambiguous = self.match(item.key)
        if i != self.active and not self.probe:
            self.active = i
            self.slots[i] = replace(self.current, signature=())
            self.last_key, self.evidence = None, 0.0
            decision = "restore"
        hist = self.current.counts.get(e.key, History())
        q = hist.probability(e.outcome) if e.outcome is not None else None
        inc = log(0.5 / q) if q is not None and hist.n >= 8 else 0.0
        if self.probe:
            p = self.probe
            comparable = e.key == p.key and e.outcome is not None
            p = self.probe = Probe(
                p.key, (*p.pending, item), p.score + (inc if comparable else 0.0), p.n + int(comparable)
            )
            decision = "probe"
            if p.n >= 3 and p.score > log(16):
                decision = self._resolve(cell, "split")
            elif p.n >= 3 and p.score < log(4):
                decision = self._resolve(cell, "false_alarm")
            elif p.n >= 4 or len(p.pending) >= 8:
                decision = self._resolve(cell, "uncertain")
        else:
            previous = self.evidence if self.last_key == e.key else 0.0
            self.last_key = e.key
            self.evidence = 0.0 if e.correction else max(0.0, previous + inc)
            if self.evidence > log(4):
                self.probe = Probe(e.key, (item,), inc)
                decision = "probe"
            else:
                self._apply(cell, item, ambiguous=ambiguous)
                if e.correction:
                    decision = "correction"
        if self.probe:
            # Suppression is bypassed while the reference slot remains exactly recoverable.
            old = self.current.h if self.tentative is None else self.tentative
            self.tentative = cell(
                item.x, old, dt=e.dt, code=CODES[self.active].to(old.device), intervention=self.intervention
            ).h
        else:
            self.tentative = None
        self.decisions.append((e.uid, decision, self.active, q))
        return self.tentative if self.probe else self.current.h
