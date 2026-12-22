"""A single causal path for book-free and book-conditioned v7 predictions."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import Attention, Block, linear, norm, run, unit
from .event import Event
from .policies import Matcher
from .search import Book, Index, grouping, pack
from .spec import Spec


@dataclass(frozen=True)
class Options:
    rounds: int = 4
    policy: str = "learned"
    blend: float = 1.0
    final_only: bool = False
    budget: int = 256
    group: bool = False
    fixed_query: bool = False

    def __post_init__(self):
        if (
            self.rounds not in (2, 4, 6)
            or self.policy not in ("learned", "rows", "starts")
            or not 0 <= self.blend <= 1
            or not 0 <= self.budget <= 256
        ):
            raise ValueError("Invalid read settings")


@dataclass
class Result:
    hidden: torch.Tensor
    slots: tuple
    evidence: torch.Tensor
    ids: torch.Tensor
    bias: torch.Tensor
    boundary: int
    trace: tuple
    prefix: torch.Tensor
    version: str
    options: Options
    stamp: tuple
    origins: tuple


class V7(nn.Module):
    def __init__(self, s=Spec()):
        super().__init__()
        self.spec = s
        d = s.width
        self.tokens = nn.Embedding(s.vocab, d)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.prelude = Block(s)
        self.core = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.coda = Block(s)
        self.out = norm(d)
        self.matcher = Matcher(d)
        self.initial = nn.Parameter(torch.randn(1, s.slots, d) * 0.02)
        self.workspace = Block(s, slots=True)
        self.read = Attention(s)
        self.feedback = Attention(s)
        self.retain = nn.Sequential(linear(d, 192), nn.SiLU(), linear(192, d), nn.Sigmoid())
        self.event = Event(d)
        self.dq, self.dk, self.rq, self.rk, self.pq, self.pk = (linear(d, 256) for _ in range(6))
        self.scalar, self.inject, self.copy = (linear(d, 1) for _ in range(3))
        if sum(p.numel() for p in self.parameters()) != s.count():
            raise RuntimeError("Parameter ledger mismatch")

    @classmethod
    def scratch(cls, s=Spec()):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(s.seed)
            return cls(s)

    def stamp(self):
        return (id(self), *(p._version for p in self.parameters()))

    def encode(self, ids):
        return run(self.prelude, self.tokens(ids))

    def pages(self, pages, device):
        # Separate sequences, right padding only. No cross-record attention.
        ids = [torch.tensor(p.ids, device=device) for p in pages]
        x = self.encode(nn.utils.rnn.pad_sequence(ids, batch_first=True))
        states = [row[: len(p.ids)] for row, p in zip(x, pages, strict=True)]
        return ids, states, torch.stack([z.mean(0) for z in states])

    @torch.no_grad()
    def build_index(self, book, device):
        keys = []
        events = {}
        for offset in range(0, len(book.pages), 16):
            pages = book.pages[offset : offset + 16]
            _, _, pool = self.pages(pages, device)
            keys.append(self.dk(pool).cpu())
            for j, page in enumerate(pages):
                if page.event_time is not None:
                    events[offset + j] = pool[j : j + 1].cpu()
        return Index(book, torch.cat(keys)), events

    def start(self, book, pooled):
        slots = self.initial
        trace = None
        h = slots.new_zeros((1, 64))
        last = None
        for i, p in enumerate(book.pages):
            if p.event_time is None:
                continue
            dt = 1 if last is None else p.event_time - last
            h, trace = self.event(pooled[i].to(slots.device), h, dt, trace)
            last = p.event_time
        if last is not None:
            slots = torch.cat([slots[:, :1] + self.event.o(h)[:, None], slots[:, 1:]], dim=1)
        return slots

    def update(self, slots, prompt, ev, bias):
        # Null key/value is exact zero. No suffix state enters these slots.
        bank = torch.cat([prompt, ev, torch.zeros_like(prompt[:, :1])], 1)
        bias = F.pad(bias, (prompt.size(1), 1))
        proposal = self.workspace(slots + self.read(slots, bank, bias))
        return slots + (proposal - slots) * self.retain(proposal - slots)

    def select(self, book, candidates, q, pooled, options):
        subset = torch.stack([pooled[i] for i in candidates])

        def score(key, query):
            return F.cosine_similarity(key(subset).float(), query(q).float(), dim=-1)

        scores = 8 * (score(self.dk, self.dq) + score(self.rk, self.rq))
        if options.group:
            scores = scores - scores.new_tensor(grouping([book.pages[i] for i in candidates]))
        chosen = pack(book, candidates, scores, options.budget)
        return chosen, dict(zip(candidates, scores.unbind(), strict=True))

    def forward(self, ids, boundary, book=Book(), options=Options(), *, cache=None):
        """One isolated sequence per request. boundary is a zero-based last prompt index."""
        if ids.ndim != 1 or not 0 <= boundary < len(ids) <= 1024:
            raise ValueError("Single unpadded sequence with a visible boundary required")
        if options.final_only and boundary != len(ids) - 1:
            raise ValueError("Final-only diagnostic expects a prompt")
        cut = boundary + 1
        prefix = ids[:cut]
        if cache is not None:
            if (
                self.training
                or torch.is_grad_enabled()
                or cache.stamp != self.stamp()
                or cache.options != options
                or options.final_only
                or cache.version != book.version
                or not torch.equal(prefix, cache.prefix)
            ):
                raise ValueError("Stale or incompatible inference cache")
        x = self.encode(ids[None])
        ev = x[:, :0]
        mem = ids[:0]
        bias = x.new_empty((1, 0))
        chosen = ()
        calls = []
        history = []
        use = bool(book.pages and options.budget)
        if cache is None and use:
            index, events = self.build_index(book, ids.device)
            slots = self.start(book, events)
            rows, states, pooled = {}, {}, {}
            terms = tuple(dict.fromkeys(prefix.tolist()))
            extra = ()
        else:
            slots = self.initial
        for r in range(options.rounds):
            for block in self.core:
                x = run(block, x)
            z = unit(x)
            scalar = run(self.matcher, z, ids[None], options.policy, options.blend, options.final_only)
            x = x + self.scalar(z).sigmoid() * scalar * z
            if cache is not None:
                slots = cache.slots[r]
                ev, mem, bias = cache.evidence[None], cache.ids, cache.bias[None]
            else:
                if use:
                    current = unit(x[0, boundary] + slots[0].mean(0))
                    if r == 0 or not options.fixed_query:
                        query = current
                    if r < 4:
                        query_terms = terms + extra
                        found = index.fetch(query_terms, self.dq(query))
                        candidates = tuple(dict.fromkeys(found + chosen))
                        missing = [i for i in candidates if i not in pooled]
                        if missing:
                            live = self.pages([book.pages[i] for i in missing], ids.device)
                            for target, values in zip((rows, states, pooled), live, strict=True):
                                target.update(zip(missing, values, strict=True))
                    chosen, scores = self.select(book, candidates, current, pooled, options)
                    if chosen:
                        ev = torch.cat([states[i] for i in chosen])[None]
                        mem = torch.cat([rows[i] for i in chosen])
                        bias = torch.cat([(scores[i] - math.log(len(rows[i]))).expand(len(rows[i])) for i in chosen])[
                            None
                        ]
                        if not options.fixed_query and r < 3:
                            with torch.no_grad():
                                sim = F.cosine_similarity(self.dk(ev[0]).float(), self.dq(current).float(), dim=-1)
                                extra = tuple(dict.fromkeys(mem[sim.argsort(descending=True, stable=True)].tolist()))[
                                    :4
                                ]
                    else:
                        ev, mem, bias = x[:, :0], ids[:0], x.new_empty((1, 0))
                    if r < 4:
                        calls.append(
                            dict(
                                terms=query_terms,
                                edition=book.scope.edition if book.scope else None,
                                fetched=tuple(book.pages[i].uid for i in found),
                                query=self.dq(query).detach().float().cpu(),
                                candidates=tuple(book.pages[i].uid for i in candidates),
                                scores=torch.stack(list(scores.values())).detach().cpu(),
                                retained=tuple(book.pages[i].uid for i in chosen),
                                excluded=tuple(book.pages[i].uid for i in candidates if i not in chosen),
                            )
                        )
                slots = run(self.update, slots, x[:, :cut], ev, bias)
            history.append(slots)
            feedback = run(self.feedback, x, slots)
            allowed = (torch.arange(len(ids), device=x.device) >= boundary)[:, None]
            x = x + allowed * self.inject(unit(x)).sigmoid() * feedback
        h = self.out(run(self.coda, x))[0]
        return Result(
            h,
            tuple(history),
            ev[0],
            mem,
            bias[0],
            boundary,
            cache.trace if cache else tuple(calls),
            prefix.clone(),
            book.version,
            options,
            self.stamp(),
            cache.origins if cache else tuple(book.pages[i].uid for i in chosen),
        )

    def pointer(self, h, evidence, bias):
        return (self.pq(h).float() @ self.pk(evidence).float().T / 16 + bias).softmax(-1)

    def probabilities(self, result):
        h = result.hidden
        vocab = F.linear(h, self.tokens.weight).float().softmax(-1)
        if not result.ids.numel():
            return vocab
        p = self.pointer(h, result.evidence, result.bias)
        # Group before the scatter. Parallel CUDA adds to repeated indices can
        # otherwise round differently after a checkpoint reload.
        values, inverse = result.ids.unique(return_inverse=True)
        with torch.autocast(h.device.type, enabled=False):
            grouped = p @ F.one_hot(inverse, len(values)).float()
        copy = torch.zeros_like(vocab).index_copy(1, values, grouped)
        gate = self.copy(h).float().sigmoid()
        gate = gate * (torch.arange(len(h), device=h.device) >= result.boundary)[:, None]
        return vocab.lerp(copy, gate)

    def _loss(self, h, targets, allowed, evidence, ids, bias):
        logits = F.linear(h, self.tokens.weight).float()
        loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
        if ids.numel():
            copy = (self.pointer(h, evidence, bias) * (targets[:, None] == ids)).sum(-1)
            gate = self.copy(h).float().squeeze(-1)
            mixture = torch.logaddexp(-loss + F.logsigmoid(-gate), copy.clamp_min(1e-35).log() + F.logsigmoid(gate))
            loss = torch.where(allowed, -mixture, loss)
        return loss.masked_fill(targets == -100, 0).sum()

    def loss(self, result, targets, chunk=256):
        if targets.shape != (len(result.hidden),) or chunk < 1:
            raise ValueError("Expected one shifted target per position")
        allowed = torch.arange(len(targets), device=targets.device) >= result.boundary
        losses = [
            run(self._loss, h, y, a, result.evidence, result.ids, result.bias)
            for h, y, a in zip(result.hidden.split(chunk), targets.split(chunk), allowed.split(chunk), strict=True)
        ]
        return sum(losses) / (targets != -100).sum().clamp_min(1)
