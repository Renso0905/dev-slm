"""Transactional, branch-only continual learning on a private successor copy."""

from copy import deepcopy
from math import inf, isfinite

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.development import digest


def proposal(mu, sigma, prior, scale, g_mu, g_sigma, history):
    v, v0 = sigma.square(), scale.square()
    return (
        mu - v * g_mu + v * (prior - mu) / (history * v0),
        sigma - 0.5 * v * g_sigma + sigma * (1 - v / v0) / (2 * history),
    )


class Envelope:
    def __init__(self):
        self.history = []

    def factor(self, norm, desensitization=0.0):
        if not isfinite(norm) or not 0 <= desensitization <= 1:
            raise FloatingPointError("Invalid gradient telemetry")
        if len(self.history) < 100:
            return 1.0
        ceiling = (2 + desensitization) * max(1e-12, float(torch.tensor(self.history).quantile(0.95)))
        return min(1.0, ceiling / max(norm, 1e-12))


class MESU:
    def __init__(self, base, *, history=128, scale=0.01, seed=1701, guarded=True, envelope=False):
        if base.arm != "BACA" or history <= 0 or not (isfinite(history) or history == inf) or scale not in (0.01, 0.05):
            raise ValueError("Expected BACA, positive history and a supported prior scale")
        if getattr(base, "mesu_owned", False) or base.core._merged_entry_weights is not None:
            raise ValueError("Start once from the unmerged joint checkpoint")
        self.origin = _fingerprint(base)
        self.model = deepcopy(base).train().requires_grad_(False)
        self.model.mesu_owned = True
        self.model.zero_grad(set_to_none=True)
        self.params = dict(self.model.cell.requires_grad_(True).named_parameters())
        if sum(p.numel() for p in self.params.values()) != 23648 or any(
            p.dtype != torch.float32 for p in self.params.values()
        ):
            raise ValueError("Unexpected protected partition")
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.history, self.guarded = history, guarded
        self.envelope = Envelope() if envelope else None
        self.prior = {k: p.detach().clone() for k, p in self.params.items()}
        self.scale = {
            k: torch.full_like(p, scale * max(0.01, float(p.square().mean().sqrt()))) for k, p in self.prior.items()
        }
        self.sigma = deepcopy(self.scale)
        self.updates = 0
        self.seen = set()
        self.records = set()

    def state_dict(self):
        return deepcopy(
            dict(
                origin=self.origin,
                tier=self.model.cfg.tier,
                history=self.history,
                guarded=self.guarded,
                updates=self.updates,
                seen=sorted(self.seen),
                records=sorted(self.records),
                rng=self.rng.get_state(),
                prior=self.prior,
                scale=self.scale,
                sigma=self.sigma,
                mean={k: p.detach() for k, p in self.params.items()},
                envelope=self.envelope.history if self.envelope else None,
            )
        )

    @torch.no_grad()
    def load_state_dict(self, state):
        if (
            state.keys() != self.state_dict().keys()
            or state["origin"] != self.origin
            or state["tier"] != self.model.cfg.tier
            or state["history"] != self.history
            or state["guarded"] != self.guarded
            or (state["envelope"] is None) != (self.envelope is None)
            or not 0 <= len(set(state["seen"])) <= state["updates"]
        ):
            raise ValueError("Incompatible posterior")
        for field in ("prior", "scale", "mean", "sigma"):
            group = state[field]
            if list(group) != list(self.params):
                raise ValueError("Unexpected parameters")
            for k, p in group.items():
                if (
                    p.shape != self.params[k].shape
                    or p.dtype != torch.float32
                    or not p.isfinite().all()
                    or field == "sigma"
                    and not (p > 0).all()
                    or field in ("prior", "scale")
                    and not torch.equal(p.to(self.params[k].device), getattr(self, field)[k])
                ):
                    raise ValueError("Invalid posterior or prior")
        self.rng.set_state(state["rng"].cpu())
        self.updates = state["updates"]
        self.seen = set(state["seen"])
        self.records = set(state["records"])
        for k, p in self.params.items():
            p.copy_(state["mean"][k])
            self.sigma[k].copy_(state["sigma"][k])
        if self.envelope:
            self.envelope.history = list(state["envelope"])

    def step(self, uid, loss_fn, *, replay=False, desensitization=0.0):
        if not uid or (uid in self.seen) != replay:
            raise ValueError("Duplicate, missing or unrecognized replay ID")
        before = self.rng.get_state()
        means = {k: p.detach().clone() for k, p in self.params.items()}
        try:
            noise = {k: torch.randn(p.shape, generator=self.rng).to(p.device) for k, p in means.items()}
            gradients, losses = [], []
            for sign in (1, -1):
                with torch.no_grad():
                    for k, p in self.params.items():
                        p.copy_(means[k] + sign * self.sigma[k] * noise[k])
                loss = loss_fn(self.model)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid sampled loss")
                gradients.append(torch.autograd.grad(loss, tuple(self.params.values())))
                losses.append(float(loss.detach()))
            gm = [(a + b) * 0.5 for a, b in zip(*gradients)]
            gs = [(a - b) * 0.5 * eps for (a, b), eps in zip(zip(*gradients), noise.values())]
            norm = float(torch.cat([t.flatten() for t in gm + gs]).norm())
            if not isfinite(norm):
                raise FloatingPointError("Invalid paired gradients")
            factor = self.envelope.factor(norm, desensitization) if self.envelope else 1.0
            proposals, hits = {}, 0
            for k, a, b in zip(self.params, gm, gs):
                m, s = proposal(
                    means[k], self.sigma[k], self.prior[k], self.scale[k], factor * a, factor * b, self.history
                )
                if not (m.isfinite() & s.isfinite() & (s > 0)).all():
                    raise FloatingPointError("Rejected posterior")
                if self.guarded:
                    bounded = s.clamp(0.05 * self.scale[k], 2 * self.scale[k])
                    hits += int((s != bounded).sum())
                    s = bounded
                proposals[k] = m, s
        except BaseException:
            self.rng.set_state(before)
            raise
        finally:
            with torch.no_grad():
                for k, p in self.params.items():
                    p.copy_(means[k])
        with torch.no_grad():
            for k, (m, s) in proposals.items():
                self.params[k].copy_(m)
                self.sigma[k] = s
        self.updates += 1
        self.seen.add(uid)
        if self.envelope:
            self.envelope.history.append(norm)
        return dict(loss=sum(losses) / 2, draws=2, norm=norm, factor=factor, bound_hits=hits, updates=self.updates)

    def learn(self, delivery, loops, *, replay=False):
        from .stream import development_loss

        records = {
            digest([row.scope.world, row.scope.edition, event.source, event.revision, event.uid])
            for row in delivery.rows
            for event in row.events
        }
        if not records or (not replay and records & self.records) or (replay and not records <= self.records):
            raise ValueError("Missing or duplicate observation across deliveries")

        def objective(model):
            loss, metrics = development_loss(model, delivery, loops)
            if metrics.get("ambiguous") or delivery.prepared.stats["fixture"]:
                raise ValueError("Unresolved or ineligible observations")
            return loss

        result = self.step(delivery.fingerprint, objective, replay=replay)
        self.records.update(records)
        return result
