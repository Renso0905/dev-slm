"""v7.2 recurrent reader with pre-search revision and action-aware next-token prediction."""

from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import linear, run, unit
from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v71.model import (
    ACTIONS,
    INJECT,
    LOCAL,
    PRIVATE,
    QUALITY,
    RELATION,
    SEARCH,
    TRUST,
    V71,
)
from dev_slm_liquid.v71.model import Reading as BaseReading
from dev_slm_liquid.v71.model import Search as BaseSearch

from .catalog import Catalog, Codec
from .decoder import Decoder, spans
from .reason import Bank, Path, extract
from .spec import Backbone, Options, Spec
from .support import Support, inspect_path


@dataclass
class Reading(BaseReading):
    path: tuple
    support: Support
    action_logits: torch.Tensor
    codec_id: int


class Search(BaseSearch):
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
        chosen = self.packed
        trace = dict(
            terms=terms,
            fetched=tuple(book.pages[i].uid for i in found),
            candidates=tuple(book.pages[i].uid for i in self.candidates),
            packed=tuple(book.pages[i].uid for i in self.packed),
            retained=tuple(book.pages[i].uid for i in chosen),
            scores=torch.stack(list(scores.values())).detach().cpu(),
            query=model.dq(self.query).detach().float().cpu(),
            edition=book.scope.edition if book.scope else None,
        )
        return chosen, scores, trace


class V72(V71):
    def __init__(self, s=Spec()):
        super().__init__(Backbone(**asdict(s)))
        self.spec = s
        self.private = Bank(s.width)
        self.decoder = Decoder(s.width)
        self.roles = linear(s.width, 64)
        self.verify_query = linear(s.width, 64)
        self.verify_key = linear(s.width, 64)
        count = sum(p.numel() for p in self.parameters())
        if count != s.count() or count > 100_000_000:
            raise ValueError("Invalid v7.2 ledger")

    @classmethod
    def scratch(cls, s=Spec()):
        return super().scratch(s)

    def assess(self, q, evidence, decision, options):
        # Log-mean-exp over admitted tokens against a null score. No support labels.
        if options.verify and len(evidence):
            scores = 4 * F.cosine_similarity(self.verify_query(q).float(), self.verify_key(evidence).float(), dim=-1)
            strength = scores.logsumexp(0) - scores.new_tensor(len(scores)).log()
        else:
            strength = q.new_zeros(())
        prior = decision.new_tensor([0.0, -4.0, -4.0])
        return decision[1:4] + prior + torch.stack((strength, -strength.abs(), -strength))

    def forward(self, ids, boundary, book=Book(), options=Options(), *, cache=None, tokenizer=None):
        if ids.ndim != 1 or not 0 <= boundary < len(ids) <= 1024:
            raise ValueError("Expected an unpadded sequence and last prompt index")
        if options.final_only and boundary != len(ids) - 1:
            raise ValueError("Final-only intervention requires a prompt")
        if self.training and (options.adaptive or options.select_pass == "best"):
            raise ValueError("Hard routing is evaluation only")
        cut = boundary + 1
        prefix = ids[:cut]
        if tokenizer is not None and tokenizer.vocab_size != self.spec.vocab:
            raise ValueError("Tokenizer size mismatch")
        if cache is not None and (
            self.training
            or torch.is_grad_enabled()
            or options.final_only
            or not isinstance(cache, Reading)
            or cache.stamp != self.stamp()
            or cache.version != book.version
            or cache.codec_id != id(tokenizer)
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
        version = book.version
        search = path = None
        if cache is None and active:
            catalog = Catalog(book, tuple(prefix.tolist()), Codec(tokenizer, options.separator))
            book = catalog.book
            if book.pages:
                search = Search(self, book, prefix)
                path = Path(catalog, options)
        slots = self.initial
        history, deltas, trace, passes, controls = [], [], [], [], []
        banks = {}
        action = "answer"
        rounds = options.rounds if cache is None else len(cache.slots)
        snapshot = None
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

                    packed, scores, info = search.read(self, q, options, fetch)
                    info.update(pending=catalog.pending, switches=catalog.switches, surprises=catalog.conflicts)
                    facts, vectors = extract(self, catalog, packed, search.states, q)
                    if options.episodic:
                        private, banks = self.private(self.event, catalog, packed, facts, vectors, search.states, q)
                        delta = delta + c[PRIVATE].sigmoid() * private
                    hop = None
                    if options.evidence and packed:
                        chosen = packed
                        ev, mem, bias = search.evidence(chosen, scores)
                        relation, hop = path.step(self.binding, facts, vectors, q, r)
                        if hop:
                            info["edge"] = (hop.source, hop.reverse, hop.endpoint)
                            delta = delta + c[RELATION].sigmoid() * relation
                        if not options.fixed_query:
                            bridge = path.hops[-1].endpoint if path.hops else ()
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

                action_logits = self.assess(q, ev, decision, options)
                if (
                    search
                    and hop
                    and (
                        options.target_hop == len(path.hops)
                        or (options.target_hop is None and path.ordered and not path.remaining)
                    )
                ):
                    # Save the actual source pack and decoder state at the requested depth.
                    snapshot = (r, chosen, ev, mem, bias, banks, action_logits)
                if options.adaptive and r >= 1:
                    if path and ((path.remaining and path.hops) or (options.target_hop and not path.selected)):
                        action = "continue"
                    else:
                        choices = torch.cat((decision[:1], action_logits))
                        action = ACTIONS[int(choices.argmax())]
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

            if snapshot is not None:
                k, chosen, ev, mem, bias, banks, action_logits = snapshot
                selection = F.one_hot(ids.new_tensor(k), len(passes)).float()
                if options.adaptive:
                    action = ACTIONS[1 + int(action_logits.argmax())]
        mixed = sum(w * p for w, p in zip(selection, passes, strict=True))
        # An adaptive depth chosen at the boundary must not signal later input to earlier positions.
        x = torch.where(allowed, mixed, passes[1] if options.adaptive else x)
        x = run(self.coda, x)
        hidden = self.out(run(self.output_block, x) if options.refine else x)[0]
        if cache is not None:
            return Reading(**{**vars(cache), "hidden": hidden})

        support = inspect_path(path)
        if action == "continue":
            action = "abstain"
        if options.grounded and not support.sufficient:
            action = "clarify" if support.reason in ("ambiguous evidence", "unconfirmed evidence") else "abstain"
        return Reading(
            hidden,
            tuple(history),
            ev,
            mem,
            bias,
            boundary,
            tuple(trace),
            prefix.clone(),
            version,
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
            tuple(path.hops) if path else (),
            support,
            action_logits,
            id(tokenizer),
        )
