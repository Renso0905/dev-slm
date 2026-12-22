"""Session-owned neural state. Confirmed chronological appends advance it once."""

from copy import copy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v71.memory import contains
from dev_slm_liquid.v72.catalog import revised
from dev_slm_liquid.v73.liquid import Prototypes, State, Trace


@dataclass
class Subject(State):
    addresses: dict


def innovation(key, addresses):
    """Suppress change along recent other property keys, with bounded gain."""
    if not addresses:
        return key
    k = torch.stack(list(addresses.values()))
    gram = k @ k.T + 1e-5 * torch.eye(len(k), device=k.device)
    residual = key - k.T @ torch.linalg.solve(gram, k @ key)
    return residual / torch.dot(key, residual).clamp_min(0.2)


@dataclass
class Snapshot:
    key: tuple
    log: tuple
    banks: dict
    clusters: Prototypes
    minimum: torch.Tensor


class Memory:
    def __init__(self):
        self.clear()

    def clear(self):
        self.current = None
        self.index_entry = None
        self.writes = 0

    def prepare(self, model, catalog, options, *, live=False):
        if live and (model.training or torch.is_grad_enabled()):
            raise ValueError("Persistent state is inference only")
        pages = catalog.book.pages
        facts = catalog.facts
        ordered = sorted(
            (i for i, p in enumerate(pages) if p.event_time is not None and len(p.ids) <= options.budget),
            key=lambda i: (pages[i].event_time, pages[i].uid),
        )
        # Keep the most recent bounded history plus older explicitly mentioned subjects.
        # Every confirmed record remains independently searchable.
        hot = [i for i in ordered if i in facts and contains(catalog.prompt, facts[i].subject)]
        if len(ordered) > options.history:
            keep = set(hot[-(options.history // 2 or 1) :])
            for i in reversed(ordered):
                if len(keep) >= options.history:
                    break
                keep.add(i)
            ordered = [i for i in ordered if i in keep]
        scope = catalog.book.scope
        scope_key = (scope.world, scope.split, scope.edition, scope.session, scope.grants) if scope else None
        key = (model.stamp(), model.initial.device, scope_key, catalog.context, options, tuple(catalog.lexicon.items()))
        log = tuple((pages[i], facts.get(i)) for i in ordered)
        old = self.current
        if not old or old.key != key or old.log != log[: len(old.log)]:
            old = Snapshot(key, (), {}, Prototypes(options), model.initial.new_ones(()))
        indices = ordered[len(old.log) :]
        if indices:
            with torch.autocast(model.initial.device.type, enabled=False):
                old = self.append(model, catalog, options, old, log, indices)
        if live:
            self.current = old
            self.writes += len(indices)
        return old

    def append(self, model, catalog, options, snapshot, log, indices):
        old = snapshot
        clusters = copy(old.clusters)
        clusters.centers = list(clusters.centers)
        banks = old.banks.copy()
        pages = catalog.book.pages
        facts = catalog.facts
        event = model.event
        self_bank = model.private
        states = {}
        for offset in range(0, len(indices), 16):
            batch = indices[offset : offset + 16]
            _, rows, _ = model.pages([pages[i] for i in batch], model.initial.device)
            states.update(zip(batch, rows, strict=True))
        gains = []
        for i in sorted(indices, key=lambda i: (pages[i].event_time, pages[i].uid)):
            p, z = pages[i], states[i].float()
            if i in facts:
                f = facts[i]
                s, r, value = (unit(z[a:b].mean(0)) for a, b in f.slices)
                cue = (s + r) / 2
                address = catalog.context, f.subject
                signature = f.predicate, f.obj
                # The catalog already removed tentative writes. A later probe may
                # change the response policy, never replay the confirmed past differently.
                reliable = i in catalog.facts
            else:
                cue = value = z.mean(0)
                address = (None, p.uid)
                signature = ()
                reliable = False
            old = banks.get(address)
            zero = z.new_zeros(64)
            h = old.h if old else zero
            matrix = old.matrix if old else z.new_zeros(32, 16)
            same = bool(old and reliable and old.signature == signature and not revised(p.uid))
            count = old.repeats + 1 if same else 1
            trace = old.trace if same else Trace(zero, zero)
            gap = p.event_time - old.last if old else 0
            key = F.normalize(self_bank.key(unit(cue)), dim=0)
            val = self_bank.value(unit(value)).tanh()
            cluster, code = clusters.assign(key)
            # Feed the addressed state back into the four timescale groups.
            previous = key @ matrix
            latent = h + previous.repeat(4) if options.liquid_write else h
            candidate, rate, write, trace, gain = event.adapt(z.mean(0), latent, code, trace, count >= 4, options)
            gains.append(gain.detach())
            if options.retention and gap:
                h = h * torch.exp(-rate * gap)
                if options.liquid_write:
                    matrix = matrix * torch.exp(-rate.view(4, 16).mean(0) * gap)
            h = torch.lerp(h, candidate, write)
            previous = key @ matrix
            if options.liquid_write:
                # Each destination has four bounded relaxation rates. Keep an
                # explicit object path while learning the innovation and its size.
                proposal = (val + candidate.view(4, 16).mean(0)).tanh()
                target = previous + (proposal - previous) * write.view(4, 16).mean(0)
            else:
                target = val
            addresses = old.addresses.copy() if old else {}
            write_key = key
            if signature and options.protect_keys:
                addresses.pop(signature[0], None)
                write_key = innovation(key, addresses)
                addresses[signature[0]] = key.detach()
                if len(addresses) > 16:
                    addresses.pop(next(iter(addresses)))
            matrix = matrix + torch.outer(write_key, target - previous)
            banks[address] = Subject(h, trace, matrix, p.event_time, signature, count, cluster, addresses)

        return Snapshot(snapshot.key, log, banks, clusters, torch.minimum(snapshot.minimum, torch.stack(gains).amin()))


def recall(model, snap, catalog, q, packed=None):
    # Before retrieval only an explicitly mentioned subject can steer search.
    names = set()
    if packed is not None:
        for i in packed:
            p = catalog.book.pages[i]
            if p.event_time is not None:
                names.add((catalog.context, catalog.facts[i].subject) if i in catalog.facts else (None, p.uid))
    banks = {
        k: v
        for k, v in snap.banks.items()
        if k in names or (packed is None and k[0] is not None and contains(catalog.prompt, k[1]))
    }
    if not banks:
        return torch.zeros_like(q), {}, {}
    with torch.autocast(q.device.type, enabled=False):
        private = model.private
        query = F.normalize(private.query(unit(q.float())), dim=0)
        reads = torch.stack([query @ s.matrix for s in banks.values()])
        hidden = torch.stack([s.h for s in banks.values()])
        weights, probs = snap.clusters.mix(query, [s.cluster for s in banks.values()], reads)
        mixed = private.out(reads) + model.event.o(private.post(hidden))
        info = dict(
            context_weights=probs.detach(),
            subject_weights=weights.detach(),
            prototypes=len(snap.clusters.centers),
            min_gain=snap.minimum,
            history=len(snap.log),
        )
        return weights @ mixed, banks, info
