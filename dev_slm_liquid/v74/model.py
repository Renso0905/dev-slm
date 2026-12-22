"""Single causal reader for v7.4 Integrated Liquid."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import run, unit
from dev_slm_liquid.v7.search import Book
from dev_slm_liquid.v71.blocks import Refiner
from dev_slm_liquid.v71.model import ACTIONS, INJECT, LOCAL, PRIVATE, QUALITY, RELATION, SEARCH, TRUST
from dev_slm_liquid.v72.catalog import Codec
from dev_slm_liquid.v72.decoder import spans
from dev_slm_liquid.v72.reason import extract
from dev_slm_liquid.v72.support import Support
from dev_slm_liquid.v73.model import V73
from dev_slm_liquid.v73.model import Reading as Previous

from .decoder import Decoder, endpoint
from .features import Features
from .journal import Catalog
from .memory import Memory, recall
from .path import Path
from .search import Search
from .spec import Options, Prior, Spec


@dataclass
class Reading(Previous):
    endpoint: tuple | None


class V74(V73):
    def __init__(self, s=Spec()):
        from dataclasses import asdict

        super().__init__(Prior(**asdict(s)))
        self.spec = s
        self.input_block = Refiner(s)
        self.output_block = Refiner(s)
        self.features = Features(s.width)
        self.decoder = Decoder(s.width)
        if sum(p.numel() for p in self.parameters()) != s.count() or s.count() > 100_000_000:
            raise ValueError("v7.4 ledger mismatch")

    @classmethod
    def scratch(cls, s=Spec()):
        return super().scratch(s)

    def forward(self, ids, boundary, book=Book(), options=Options(), *, cache=None, tokenizer=None, memory=None):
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
        anchor = x
        allowed = (torch.arange(len(ids), device=x.device) >= boundary)[:, None]
        if options.local:
            f = run(self.local.observe, x)
            h = f

        active = options.search and options.budget and book.pages and (options.evidence or options.episodic)
        version = book.version
        search = path = state = None
        if cache is None and memory is not None and not book.pages:
            memory.clear()
        prior = torch.zeros_like(x[0, boundary])
        if cache is None and active:
            catalog = Catalog(book, tuple(prefix.tolist()), Codec(tokenizer, options.separator), options)
            book = catalog.book
            if book.pages:
                search = Search(self, catalog, prefix)
                path = Path(catalog, options)
                if options.episodic and options.persistent:
                    state = (memory or Memory()).prepare(self, catalog, options, live=memory is not None)
                    prior, _, _ = recall(self, state, catalog, x[0, boundary])
        slots = self.initial
        history, deltas, trace, passes, controls = [], [], [], [], []
        banks = {}
        action = "answer"
        rounds = options.rounds if cache is None else len(cache.slots)
        snapshot = None
        for r in range(rounds):
            x = run(self.features, x, anchor, tuple(passes), options)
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
                steer = self.features.feedback(prior) if options.liquid_search else torch.zeros_like(q)
                search_q = unit(q + steer)
                c = self.control(q).float()
                ev, mem, bias = x[0, :0], ids[:0], x.new_empty(0)
                delta = torch.zeros_like(q)
                chosen = ()
                info = dict(fetched=(), packed=(), retained=())
                banks = {}
                if search is not None:
                    fetch = r == 0 or not options.adaptive or bool(c[SEARCH] >= 0)

                    packed, scores, info = search.read(self, search_q, options, fetch)
                    info.update(
                        pending=catalog.pending,
                        switches=catalog.switches,
                        surprises=catalog.conflicts,
                        regime=catalog.context,
                        transitions=catalog.events,
                    )
                    facts, vectors = extract(self, catalog, packed, search.states, q)
                    if options.episodic:
                        if state is not None:
                            private, banks, diagnostics = recall(self, state, catalog, q, packed)
                        else:
                            private, banks, diagnostics = self.private(
                                self.event, catalog, packed, facts, vectors, search.states, q, options
                            )
                        prior = private
                        info["liquid_query"] = float(steer.detach().norm())
                        info["liquid"] = diagnostics
                        delta = delta + c[PRIVATE].sigmoid() * private
                    hop = None
                    if options.evidence and packed:
                        chosen = packed
                        relation_q = unit(q + self.features.feedback(prior)) if options.liquid_relation else q
                        relation, hop = path.step(self.binding, facts, vectors, relation_q, r)
                        chosen = search.with_endpoint(chosen, path, options)
                        ev, mem, bias = search.evidence(chosen, search.admitted)
                        info["decoder_pack"] = tuple(book.pages[i].uid for i in chosen)
                        info.update(
                            paths=path.alternatives,
                            backtracks=path.backtracks,
                            liquid_relation=float((relation_q - q).detach().norm()) if options.liquid_relation else 0.0,
                        )
                        delta = delta + c[RELATION].sigmoid() * relation
                        if hop:
                            info["edge"] = (hop.source, hop.reverse, hop.endpoint)
                        if not options.fixed_query:
                            bridge = path.bridge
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
                    if snapshot is None or snapshot[8] != path.support():
                        snapshot = (r, chosen, ev, mem, bias, banks, action_logits, path.hops, path.support(), q)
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
        if cache is None:
            support = path.support() if path else Support(False, "no anchored path")
            selected_path = path.hops if path else ()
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
                k, chosen, ev, mem, bias, banks, action_logits, selected_path, support, q = snapshot
                path.hops = selected_path
                path.check = support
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

        pointer = endpoint(self, path, chosen, book, ev, q, options)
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
            tuple(selected_path),
            support,
            action_logits,
            id(tokenizer),
            tuple(search.pools) if search else (),
            pointer,
        )
