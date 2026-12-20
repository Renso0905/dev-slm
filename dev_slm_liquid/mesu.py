"""Transactional, branch-only continual learning on a private successor copy."""

from copy import deepcopy
from dataclasses import asdict
from math import inf, isfinite

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.development import digest

from .relational import V3


def increments(mu, sigma, prior, scale, g_mu, g_sigma, history):
    v, v0 = sigma.square(), scale.square()
    return (
        -v * g_mu + v * (prior - mu) / (history * v0),
        -0.5 * v * g_sigma + sigma * (1 - v / v0) / (2 * history),
    )


def proposal(mu, sigma, prior, scale, g_mu, g_sigma, history):
    dm, ds = increments(mu, sigma, prior, scale, g_mu, g_sigma, history)
    return mu + dm, sigma + ds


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
    def __init__(
        self,
        base,
        *,
        history=128,
        scale=0.01,
        seed=1701,
        guarded=True,
        envelope=False,
        pairs=1,
        prior_rms_floor=0.01,
        data_weight=1.0,
    ):
        if base.arm != "BACA" or history <= 0 or not (isfinite(history) or history == inf) or scale not in (0.01, 0.05):
            raise ValueError("Expected BACA, positive history and a supported prior scale")
        if getattr(base, "mesu_owned", False) or base.core._merged_entry_weights is not None:
            raise ValueError("Start once from the unmerged joint checkpoint")
        if type(pairs) is not int or not 1 <= pairs <= 32 or not 0 < prior_rms_floor <= 1:
            raise ValueError("Invalid sample count or prior RMS floor")
        if not isfinite(data_weight) or data_weight <= 0:
            raise ValueError("Expected positive finite likelihood weight")
        self.data_weight = float(data_weight)
        self.pairs = pairs
        self.origin = _fingerprint(base)
        self.design = asdict(base.design) if base.design else None
        self.model = deepcopy(base).train().requires_grad_(False)
        self.model.mesu_owned = True
        self.model.zero_grad(set_to_none=True)
        # Keep matrix addressing and the optional external router fixed during
        # continual learning. Only the existing dynamics and local output adapt.
        self.params = {
            k: p.requires_grad_(True)
            for k, p in self.model.cell.named_parameters()
            if not k.startswith(("W_k.", "query_adapter.", "key_pool", "O_mem.", "binding."))
        }
        expected = 16480 if isinstance(base.design, V3) and base.design.variant != "B" else 23648
        if sum(p.numel() for p in self.params.values()) != expected or any(
            p.dtype != torch.float32 for p in self.params.values()
        ):
            raise ValueError("Unexpected protected partition")
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.history, self.guarded = history, guarded
        self.envelope = Envelope() if envelope else None
        self.prior = {k: p.detach().clone() for k, p in self.params.items()}
        self.scale = {
            k: torch.full_like(p, scale * max(prior_rms_floor, float(p.square().mean().sqrt())))
            for k, p in self.prior.items()
        }
        self.sigma = deepcopy(self.scale)
        # Retain increments below one FP32 unit across committed updates.
        self.mean_error = {k: torch.zeros_like(p) for k, p in self.prior.items()}
        self.sigma_error = deepcopy(self.mean_error)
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
                pairs=self.pairs,
                data_weight=self.data_weight,
                design=self.design,
                mean_error=self.mean_error,
                sigma_error=self.sigma_error,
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
            or state["pairs"] != self.pairs
            or state["data_weight"] != self.data_weight
            or state["design"] != self.design
            or state["history"] != self.history
            or state["guarded"] != self.guarded
            or (state["envelope"] is None) != (self.envelope is None)
            or not 0 <= len(set(state["seen"])) <= state["updates"]
        ):
            raise ValueError("Incompatible posterior")
        for field in ("prior", "scale", "mean", "sigma", "mean_error", "sigma_error"):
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
            self.mean_error[k].copy_(state["mean_error"][k])
            self.sigma_error[k].copy_(state["sigma_error"][k])
        if self.envelope:
            self.envelope.history = list(state["envelope"])

    def step(self, uid, loss_fn, *, replay=False, desensitization=0.0):
        if not uid or (uid in self.seen) != replay:
            raise ValueError("Duplicate, missing or unrecognized replay ID")
        before = self.rng.get_state()
        means = {k: p.detach().clone() for k, p in self.params.items()}
        try:
            gm = [torch.zeros_like(p) for p in means.values()]
            gs = [torch.zeros_like(p) for p in means.values()]
            losses = []
            for _ in range(self.pairs):
                noise = {k: torch.randn(p.shape, generator=self.rng).to(p.device) for k, p in means.items()}
                gradients = []
                for sign in (1, -1):
                    with torch.no_grad():
                        for k, p in self.params.items():
                            p.copy_(means[k] + sign * self.sigma[k] * noise[k])
                    loss = loss_fn(self.model)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Invalid sampled loss")
                    gradients.append(torch.autograd.grad(loss, tuple(self.params.values())))
                    losses.append(float(loss.detach()))
                for i, (a, b, eps) in enumerate(zip(*gradients, noise.values(), strict=True)):
                    gm[i].add_(a + b, alpha=0.5 / self.pairs)
                    gs[i].add_((a - b) * eps, alpha=0.5 / self.pairs)
            norm = float(torch.cat([t.flatten() for t in gm + gs]).norm())
            if not isfinite(norm):
                raise FloatingPointError("Invalid paired gradients")
            factor = self.envelope.factor(norm, desensitization) if self.envelope else 1.0
            # Optional likelihood tempering changes both data gradients together.
            # Never amplify the prior pull or silently renormalize individual examples.
            multiplier = factor * self.data_weight
            proposals, hits = {}, 0
            for k, a, b in zip(self.params, gm, gs):
                dm, ds = increments(
                    means[k], self.sigma[k], self.prior[k], self.scale[k], multiplier * a, multiplier * b, self.history
                )
                dm = dm + self.mean_error[k]
                ds = ds + self.sigma_error[k]
                m, s = means[k] + dm, self.sigma[k] + ds
                if not (m.isfinite() & s.isfinite() & (s > 0)).all():
                    raise FloatingPointError("Rejected posterior")
                remainder = ds - (s - self.sigma[k])
                if self.guarded:
                    bounded = s.clamp(0.05 * self.scale[k], 2 * self.scale[k])
                    hits += int((s != bounded).sum())
                    remainder = remainder.masked_fill(bounded != s, 0)
                    s = bounded
                proposals[k] = m, s, dm - (m - means[k]), remainder
            motion = torch.cat([(p[0] - means[k]).flatten() for k, p in proposals.items()])
            relative = float(motion.norm() / torch.cat([p.flatten() for p in means.values()]).norm().clamp_min(1e-12))
            if not isfinite(relative) or self.data_weight > 1 and self.guarded and relative > 0.01:
                raise FloatingPointError("Rejected excessive posterior motion")
            changed = int(motion.count_nonzero())
        except BaseException:
            self.rng.set_state(before)
            raise
        finally:
            with torch.no_grad():
                for k, p in self.params.items():
                    p.copy_(means[k])
        with torch.no_grad():
            for k, (m, s, dm, ds) in proposals.items():
                self.mean_error[k], self.sigma_error[k] = dm, ds
                self.params[k].copy_(m)
                self.sigma[k] = s
        self.updates += 1
        self.seen.add(uid)
        if self.envelope:
            self.envelope.history.append(norm)
        return dict(
            loss=sum(losses) / len(losses),
            draws=len(losses),
            relative_motion=relative,
            data_weight=self.data_weight,
            changed=changed,
            norm=norm,
            factor=factor,
            bound_hits=hits,
            updates=self.updates,
        )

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
