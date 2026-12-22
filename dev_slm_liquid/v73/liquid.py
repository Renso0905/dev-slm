"""Admitted events drive the associative matrix and the 64-channel temporal state together."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm_liquid.liquid import Calibration, Trace
from dev_slm_liquid.v7.blocks import unit
from dev_slm_liquid.v7.event import Event
from dev_slm_liquid.v71.memory import Private
from dev_slm_liquid.v72.catalog import revised


class Cell(Event):
    def __init__(self, d):
        super().__init__(d)
        self.register_buffer("thresholds", torch.zeros(3, 64))

    def product(self, x, state, code=None):
        u = self.p(x.detach().float())
        z = self.pre(torch.cat([u, state], -1))
        cue = u[..., :32].detach()
        if code is not None:
            cue = cue + code
        v = self.a(z) * self.b(z) * 2 * self.g(cue).sigmoid()
        return v * torch.rsqrt(1 + v.square().mean(-1, keepdim=True))

    @torch.no_grad()
    def calibrate(self, observations):
        """Fit only on designated calibration inputs. Persist the resulting per-channel limits."""
        if observations.ndim != 2 or len(observations) < 32 or observations.size(1) != self.p.in_features:
            raise ValueError("Expected at least 32 calibration vectors")
        with torch.autocast(observations.device.type, enabled=False):
            v = self.product(observations, observations.new_zeros(len(observations), 64, dtype=torch.float))
            fit = Calibration.fit(v)
            limits = torch.stack((fit.active, fit.strong, fit.maximum))
            if not (limits[0] > 0).all():
                raise ValueError("Degenerate calibration")
            self.thresholds.copy_(limits)

    def adapt(self, x, h, code, trace, stable, options):
        v = self.product(x, h, code)
        low, high, maximum = self.thresholds
        mag = v.detach().abs()
        valid = (low > 0) & (high >= low) & (maximum >= high)
        # An outlier bypasses its own gain, without disabling other channels.
        ok = stable & valid & (mag <= maximum)
        a, d = trace.a, trace.d
        # Independent traces allow removing either process without disabling the other.
        gain = (1 - 0.25 * options.habituation * ok * a) * (1 - 0.40 * options.desensitization * ok * (mag > high) * d)
        gain = gain.clamp_min(0.5)
        trace = Trace(0.90 * a + 0.10 * (ok & (mag > low)), 0.97 * d + 0.03 * (ok & (mag > high)))
        weights = self.h.weight.detach().abs()
        total = F.linear(mag, weights)
        suppression = F.linear(mag * (1 - gain), weights) / total.clamp_min(1e-12)
        rate = F.softplus(self.rate(v)).clamp(self.nominal / 2, 2 * self.nominal)
        write = -torch.expm1(-rate) * (1 - suppression.clamp(0, 0.5))
        return self.h(v).tanh(), rate, write, trace, gain


@dataclass
class State:
    h: torch.Tensor
    trace: Trace
    matrix: torch.Tensor
    last: float
    signature: tuple
    repeats: int
    cluster: int


class Prototypes:
    """Scoped cue clusters within the admitted regime. No mixing across inactive regimes."""

    def __init__(self, options):
        self.options = options
        self.centers = []
        self.active = None

    def assign(self, key):
        if not self.options.prototypes:
            return 0, torch.zeros_like(key)
        if not self.centers:
            self.centers.append(key)
            self.active = 0
        else:
            raw = torch.stack(self.centers) @ key
            scores = raw.clone()
            scores[self.active] += 0.10
            rank = scores.detach().argsort(descending=True, stable=True)
            j = int(rank[0])
            clear = len(rank) == 1 or float((scores[j] - scores[rank[1]]).detach()) >= 0.15
            if float(raw[j].detach()) < 0.8 and len(self.centers) < 8:
                self.active = len(self.centers)
                self.centers.append(key)
            elif clear:
                self.active = j
                self.centers[j] = F.normalize(0.9 * self.centers[j] + 0.1 * key, dim=0)
        return self.active, self.centers[self.active]

    def mix(self, query, clusters, reads):
        relevance = reads.norm(dim=-1) * 4
        if not self.centers:
            return relevance.softmax(0), relevance.new_ones(1)
        ids = sorted(set(clusters))
        logits = torch.stack([self.centers[i] for i in ids]) @ query
        logits = logits + logits.new_tensor([0.1 if i == self.active else 0.0 for i in ids])
        probs = (logits / 0.1).softmax(0) if self.options.soft_context else F.one_hot(logits.argmax(), len(ids)).float()
        weights = torch.zeros_like(relevance)
        for i, prob in zip(ids, probs, strict=True):
            mask = torch.tensor([k == i for k in clusters], device=query.device)
            weights = weights + prob * relevance.masked_fill(~mask, -torch.inf).softmax(0)
        return weights, probs


class Bank(Private):
    def forward(self, event, catalog, packed, facts, vectors, states, q, options):
        with torch.autocast(q.device.type, enabled=False):
            return self.replay(event, catalog, packed, facts, vectors, states, q.float(), options)

    def replay(self, event, catalog, packed, facts, vectors, states, q, options):
        banks = {}
        pages = catalog.book.pages
        indices = [i for i in packed if pages[i].event_time is not None]
        if not indices:
            return torch.zeros_like(q), banks, {}
        clusters = Prototypes(options)
        gains = []
        for i in sorted(indices, key=lambda i: (pages[i].event_time, pages[i].uid)):
            p, z = pages[i], states[i].float()
            if i in facts:
                f = facts[i]
                s, r, value = (u.float() for u in vectors[i])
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
            zero = q.new_zeros(64)
            h = old.h if old else zero
            matrix = old.matrix if old else q.new_zeros(32, 16)
            same = bool(old and reliable and old.signature == signature and not revised(p.uid))
            count = old.repeats + 1 if same else 1
            trace = old.trace if same else Trace(zero, zero)
            gap = p.event_time - old.last if old else 0
            key = F.normalize(self.key(unit(cue)), dim=0)
            val = self.value(unit(value)).tanh()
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
            matrix = matrix + torch.outer(key, target - previous)
            banks[address] = State(h, trace, matrix, p.event_time, signature, count, cluster)

        query = F.normalize(self.query(unit(q)), dim=0)
        reads = torch.stack([query @ s.matrix for s in banks.values()])
        hidden = torch.stack([s.h for s in banks.values()])
        weights, probs = clusters.mix(query, [s.cluster for s in banks.values()], reads)
        mixed = self.out(reads) + event.o(self.post(hidden))
        diagnostics = dict(
            context_weights=probs.detach(),
            subject_weights=weights.detach(),
            prototypes=len(clusters.centers),
            min_gain=torch.stack(gains).amin(),
        )
        return weights @ mixed, banks, diagnostics
