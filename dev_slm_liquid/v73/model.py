"""Single causal reader for v7.3 Integrated Liquid."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import run, unit
from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v71.model import ACTIONS, INJECT, LOCAL, PRIVATE, QUALITY, RELATION, SEARCH, TRUST
from dev_slm_liquid.v72.catalog import Codec
from dev_slm_liquid.v72.decoder import spans
from dev_slm_liquid.v72.model import V72
from dev_slm_liquid.v72.model import Reading as Previous
from dev_slm_liquid.v72.reason import extract
from dev_slm_liquid.v72.support import Support

from .direction import Path
from .journal import Catalog
from .liquid import Bank, Cell
from .search import Search
from .spec import Options, Spec


@dataclass
class Reading(Previous):
    pools: tuple


class V73(V72):
    def __init__(self, s=Spec()):
        super().__init__(s)
        # Preserve the identical v7.2 random initialization for every shared parameter.
        previous = self.event
        self.event = Cell(s.width)
        self.event.load_state_dict(dict(previous.state_dict(), thresholds=self.event.thresholds))
        private = self.private
        self.private = Bank(s.width)
        self.private.load_state_dict(private.state_dict())
        if sum(p.numel() for p in self.parameters()) != s.count():
            raise ValueError("Parameter ledger mismatch")
        if not self.initial.is_meta:
            self.calibrate_initial()

    @classmethod
    def scratch(cls, s=Spec()):
        return super().scratch(s)

    @torch.no_grad()
    def calibrate_initial(self):
        # Independent synthetic observations, never derived from evaluation records.
        rng = torch.Generator().manual_seed(self.spec.seed + 7300)
        samples = []
        for length in (1, 4, 8, 16):
            for _ in range(4):
                ids = torch.randint(16, self.spec.vocab, (32, length), generator=rng, device="cpu")
                samples.append(self.encode(ids.to(self.initial.device)).mean(1))
        self.event.calibrate(torch.cat(samples))

    def stamp(self):
        return (*super().stamp(), self.event.thresholds._version)

    def loss(self, result, targets, chunk=256):
        language = super().loss(result, targets, chunk)
        if not result.pools:
            return language
        # A second next-token likelihood trains every feasible candidate's score.
        # Never expose omitted values to the main forward, verifier or pointer.
        y = targets[result.boundary :]
        retrieval = torch.stack([p.likelihood(y, self.spec.vocab) for p in result.pools]).mean()
        return language + 0.10 * retrieval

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
            catalog = Catalog(book, tuple(prefix.tolist()), Codec(tokenizer, options.separator), options)
            book = catalog.book
            if book.pages:
                search = Search(self, catalog, prefix)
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
                    info.update(
                        pending=catalog.pending,
                        switches=catalog.switches,
                        surprises=catalog.conflicts,
                        regime=catalog.context,
                        transitions=catalog.events,
                    )
                    facts, vectors = extract(self, catalog, packed, search.states, q)
                    if options.episodic:
                        private, banks, diagnostics = self.private(
                            self.event, catalog, packed, facts, vectors, search.states, q, options
                        )
                        info["liquid"] = diagnostics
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

        support = path.support() if path else Support(False, "no anchored path")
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
            tuple(search.pools) if search else (),
        )
