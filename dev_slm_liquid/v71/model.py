"""v7.1 causal reader. External evidence enters through a single bounded admission step."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear, norm, run, unit
from dev_slm_liquid.v7.model import V7, Result
from dev_slm_liquid.v7.search import Book, Index
from dev_slm_liquid.v7.spec import Spec as BaseSpec

from .blocks import Local, Refiner
from .decoder import Decoder, spans
from .memory import Binding, Private, resolve
from .spec import Options, Spec

ACTIONS = ("continue", "answer", "clarify", "abstain")
SEARCH, TRUST, QUALITY, LOCAL, PRIVATE, RELATION, INJECT = range(4, 11)


@dataclass
class Reading(Result):
    spans: tuple
    sources: tuple
    deltas: tuple
    selection: torch.Tensor
    decisions: torch.Tensor
    action: str
    banks: dict


class Search:
    """Per-turn cache of live candidate states. Never feed detached index events to the reader."""

    def __init__(self, model, book, prefix):
        self.book = book
        self.index = model.build_index(book, prefix.device)
        self.prompt = tuple(prefix.tolist())
        self.terms = tuple(dict.fromkeys(self.prompt))
        self.extra = ()
        self.packed = ()
        self.rows, self.states, self.pooled = {}, {}, {}
        self.query = None
        self.calls = 0

    def read(self, model, q, options, fetch):
        book = self.book
        if self.query is None or not options.fixed_query:
            self.query = q
        terms = self.terms + self.extra
        found = ()
        if fetch and self.calls < 4:
            self.calls += 1
            found = self.index.fetch(terms, model.dq(self.query))
            self.candidates = tuple(dict.fromkeys(found + self.packed))
            missing = [i for i in self.candidates if i not in self.pooled]
            if missing:
                live = model.pages([book.pages[i] for i in missing], q.device)
                for dst, values in zip((self.rows, self.states, self.pooled), live, strict=True):
                    dst.update(zip(missing, values, strict=True))
        self.packed, scores = model.select(book, self.candidates, q, self.pooled, options)
        beliefs = resolve(book, self.packed, self.prompt, options.separator)
        chosen = beliefs.retained
        trace = dict(
            terms=terms,
            fetched=tuple(book.pages[i].uid for i in found),
            candidates=tuple(book.pages[i].uid for i in self.candidates),
            packed=tuple(book.pages[i].uid for i in self.packed),
            retained=tuple(book.pages[i].uid for i in chosen),
            pending=tuple(book.pages[i].uid for branch in beliefs.pending.values() for i in branch.values()),
            switches=tuple(beliefs.switches),
            surprises=tuple(book.pages[i].uid for i in beliefs.surprises),
            scores=torch.stack(list(scores.values())).detach().cpu(),
            query=model.dq(self.query).detach().float().cpu(),
            edition=book.scope.edition if book.scope else None,
        )
        return beliefs, scores, trace

    def evidence(self, chosen, scores):
        ev = torch.cat([self.states[i] for i in chosen])
        ids = torch.cat([self.rows[i] for i in chosen])
        bias = torch.cat([(scores[i] - math.log(len(self.rows[i]))).expand(len(self.rows[i])) for i in chosen])
        return ev, ids, bias

    @torch.no_grad()
    def expand(self, model, q, ev, ids, bridge):
        self.extra = ()
        if ids.numel():
            sim = F.cosine_similarity(model.dk(ev).float(), model.dq(q).float(), dim=-1)
            self.extra = tuple(dict.fromkeys(bridge + tuple(ids[sim.argsort(descending=True, stable=True)].tolist())))[
                :4
            ]


class V71(V7):
    def __init__(self, s=Spec()):
        super().__init__(BaseSpec(**asdict(s)))
        self.spec = s
        d = s.width
        self.input_block = Refiner(s)
        self.output_block = Refiner(s)
        self.local = Local(d)
        self.private = Private(d)
        self.binding = Binding(d)
        self.control = nn.Sequential(norm(d), linear(d, 11))
        self.decoder = Decoder(d)
        actual = sum(p.numel() for p in self.parameters())
        if actual != s.count() or actual > 100_000_000:
            raise ValueError(f"Invalid v7.1 parameter budget {actual} vs {s.count()}")

    @classmethod
    def scratch(cls, s=Spec()):
        return super().scratch(s)

    def start(self, book, pooled):
        raise ValueError("Unbounded event replay is unavailable in v7.1")

    @torch.no_grad()
    def build_index(self, book, device):
        # Do not cache detached BF16 casts of dk for the live reranking pass.
        keys = []
        with torch.autocast(torch.device(device).type, enabled=False):
            for start in range(0, len(book.pages), 16):
                _, _, pool = self.pages(book.pages[start : start + 16], device)
                keys.append(self.dk(pool).cpu())
        return Index(book, torch.cat(keys))

    def forward(self, ids, boundary, book=Book(), options=Options(), *, cache=None):
        if ids.ndim != 1 or not 0 <= boundary < len(ids) <= 1024:
            raise ValueError("Expected an unpadded sequence and last prompt index")
        if options.final_only and boundary != len(ids) - 1:
            raise ValueError("Final-only intervention requires a prompt")
        if self.training and (options.adaptive or options.select_pass == "best"):
            raise ValueError("Hard routing is evaluation only")
        cut = boundary + 1
        prefix = ids[:cut]
        if cache is not None and (
            self.training
            or torch.is_grad_enabled()
            or options.final_only
            or not isinstance(cache, Reading)
            or cache.stamp != self.stamp()
            or cache.version != book.version
            or cache.options != options
            or not torch.equal(cache.prefix, prefix)
        ):
            raise ValueError("Stale or incompatible inference cache")
        x = self.encode(ids[None])
        if options.refine:
            x = run(self.input_block, x)
        allowed = (torch.arange(len(ids), device=x.device) >= boundary)[:, None]
        if options.local:
            f = run(self.local.observe, x)
            h = f
        active = options.search and options.budget and book.pages and (options.evidence or options.episodic)
        search = Search(self, book, prefix) if cache is None and active else None
        slots = self.initial
        history, deltas, trace, passes, controls = [], [], [], [], []
        banks = {}
        used = set()
        bridge = ()
        action = "answer"
        rounds = options.rounds if cache is None else len(cache.slots)
        for r in range(rounds):
            for block in self.core:
                x = run(block, x)
            z = unit(x)
            match = run(self.matcher, z, ids[None], options.policy, options.blend, options.final_only)
            x = x + self.scalar(z).sigmoid() * match * z
            if options.local:
                h, local = run(self.local, h, f, match)
                x = x + self.control(z)[..., LOCAL, None].sigmoid() * local
            if cache is None:
                q = unit(x[0, boundary] + slots[0].mean(0)) if options.working else unit(x[0, boundary])
                c = self.control(q).float()
                ev, mem, bias = x[0, :0], ids[:0], x.new_empty(0)
                delta = torch.zeros_like(q)
                chosen = ()
                info = dict(fetched=(), packed=(), retained=())
                banks = {}
                if search is not None:
                    fetch = r == 0 or not options.adaptive or bool(c[SEARCH] >= 0)
                    beliefs, scores, info = search.read(self, q, options, fetch)
                    if options.episodic:
                        private, banks = self.private(self.event, book, beliefs, search.states, q)
                        delta = delta + c[PRIVATE].sigmoid() * private
                    if options.evidence and beliefs.retained:
                        chosen = beliefs.retained
                        ev, mem, bias = search.evidence(chosen, scores)
                        if options.direction != "off":
                            relation, bridge, edge = self.binding(
                                beliefs, search.states, q, search.prompt, bridge, used, options.direction
                            )
                            if edge is not None:
                                used.add(edge[0])
                                info["edge"] = (book.pages[edge[0]].uid, edge[1], bridge)
                                delta = delta + c[RELATION].sigmoid() * relation
                        if not options.fixed_query:
                            search.expand(self, q, ev, mem, bridge)
                # Evidence trust and search strength are soft during gradient computation.
                trust = c[SEARCH].sigmoid() * c[TRUST].sigmoid()
                delta = trust * delta
                if mem.numel():
                    bias = bias + F.logsigmoid(c[SEARCH]) + F.logsigmoid(c[TRUST])
                    if not options.working:
                        delta = delta + trust * (bias.softmax(0) @ ev.float())
                if options.working:
                    slots = run(self.update, slots, x[:, :cut], ev[None], bias[None])
                    slots = torch.cat([slots[:, :1] + delta, slots[:, 1:]], 1)
                decision = self.control(x[0, boundary] + (slots[0].mean(0) if options.working else delta)).float()
                controls.append(decision)
                if options.adaptive and r >= 1:
                    action = ACTIONS[int(decision[:4].argmax())]
                info.update(
                    action=action if options.adaptive and r >= 1 else "fixed",
                    confidence=float(c[TRUST].detach().sigmoid()),
                    search=float(c[SEARCH].detach().sigmoid()),
                )
                trace.append(info)
            else:
                slots, delta = cache.slots[r], cache.deltas[r]
                decision = cache.decisions[r]
            history.append(slots)
            deltas.append(delta)
            if options.working:
                feedback = run(self.feedback, x, slots)
                x = x + allowed * self.inject(unit(x)).sigmoid() * feedback
            x = x + allowed * decision[INJECT].sigmoid() * delta
            passes.append(x)
            if cache is None and options.adaptive and r >= 1 and action != "continue":
                break
        if cache is not None:
            selection = cache.selection
        else:
            decisions = torch.stack(controls)
            # Stopping evidence and intermediate-state quality both affect the soft mixture.
            logits = decisions[:, QUALITY] + torch.logsumexp(decisions[:, 1:4], -1) - decisions[:, 0]
            selection = logits.softmax(0)
            if options.select_pass != "soft":
                best = len(passes) - 1 if options.select_pass == "last" else int(selection.argmax())
                selection = F.one_hot(ids.new_tensor(best), len(passes)).float()
        mixed = sum(w * p for w, p in zip(selection, passes, strict=True))
        # An adaptive depth chosen at the boundary must not signal later input to earlier positions.
        x = torch.where(allowed, mixed, passes[1] if options.adaptive else x)
        x = run(self.coda, x)
        hidden = self.out(run(self.output_block, x) if options.refine else x)[0]
        if cache is not None:
            return Reading(**{**vars(cache), "hidden": hidden})
        if action == "continue":
            action = "abstain"
        return Reading(
            hidden,
            tuple(history),
            ev,
            mem,
            bias,
            boundary,
            tuple(trace),
            prefix.clone(),
            book.version,
            options,
            self.stamp(),
            tuple(book.pages[i].uid for i in chosen),
            spans(book, chosen, options.spans),
            tuple(book.pages[i].uid for i in chosen for _ in book.pages[i].ids),
            tuple(deltas),
            selection,
            decisions,
            action,
            banks,
        )

    def probabilities(self, result):
        return self.decoder.probabilities(self, result)

    def loss(self, result, targets, chunk=256):
        return self.decoder.loss(self, result, targets, chunk)
