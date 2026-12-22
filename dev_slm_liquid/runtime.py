"""Versioned research checkpoints and joint training. No authority over the released pilot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.development import Pilot, digest
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule

from .architecture import DEFAULT, Architecture
from .binding import V4, V41, V412, V413, V414, V415, V416, V417, V418
from .contexts import CODEBOOK
from .liquid import EXTRA, Calibration
from .mesu import Envelope
from .model import scratch
from .relational import V3
from .scale6_arch import BALANCED_6M
from .stream import development_loss


def manifest(model):
    meta = dict(
        schema="unified-liquid-v1",
        event_schema="observed-reading-v1",
        codebook=CODEBOOK,
        arm=model.arm,
        tier=model.cfg.tier,
        seed=model.seed,
        initial_gain=model.initial_gain,
        tokenizer=TOKENIZER,
        base=model.base_hash,
        parameters=model.counts(),
        config=asdict(model.cfg),
        protocol=digest([Pilot().identity, "liquid-v1", "balanced-switch-v1"]),
    )

    if model.design is not None:
        schema = "unified-liquid-v3" if isinstance(model.design, V3) else "unified-liquid-v2"
        if isinstance(model.design, V4):
            schema = "unified-liquid-v4.1" if isinstance(model.design, V41) else "unified-liquid-v4"
        if isinstance(model.design, V412):
            schema = "unified-liquid-v4.1.2"
        if isinstance(model.design, V413):
            schema = "unified-liquid-v4.1.3"
        if isinstance(model.design, V414):
            schema = "unified-liquid-v4.1.4"
        if isinstance(model.design, V415):
            schema = "unified-liquid-v4.1.5"
        if isinstance(model.design, V416):
            schema = "unified-liquid-v4.1.6"
        if isinstance(model.design, V417):
            schema = "unified-liquid-v4.1.7"
        if isinstance(model.design, V418):
            schema = "unified-liquid-v4.1.8"
        meta.update(schema=schema, design=asdict(model.design))
        meta["protocol"] = digest([meta["protocol"], meta["schema"], meta["design"]])
    return meta


def checkpoint_design(meta):
    if meta["schema"] == "unified-liquid-v1":
        return None
    if meta["schema"] == "unified-liquid-v4.1.8" and isinstance(meta.get("design"), dict):
        return V418(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.7" and isinstance(meta.get("design"), dict):
        return V417(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.6" and isinstance(meta.get("design"), dict):
        return V416(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.5" and isinstance(meta.get("design"), dict):
        return V415(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.4" and isinstance(meta.get("design"), dict):
        return V414(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.3" and isinstance(meta.get("design"), dict):
        return V413(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1.2" and isinstance(meta.get("design"), dict):
        return V412(**meta["design"])
    if meta["schema"] == "unified-liquid-v4.1" and isinstance(meta.get("design"), dict):
        return V41(**meta["design"])
    if meta["schema"] == "unified-liquid-v4" and isinstance(meta.get("design"), dict):
        return V4(**meta["design"])
    if meta["schema"] == "unified-liquid-v3" and isinstance(meta.get("design"), dict):
        return V3(**meta["design"])
    if meta["schema"] != "unified-liquid-v2" or not isinstance(meta.get("design"), dict):
        raise ValueError("Unknown architecture schema")
    return Architecture(**meta["design"])


def initialize(path, tokenizer, arm="BACA", *, seed=1701, gain=1.0, rotate=False, design=DEFAULT, size="2M"):
    if sha(tokenizer) != TOKENIZER:
        raise ValueError("Wrong tokenizer")
    model = scratch(arm, seed, gain, rotate=rotate, design=design, size=size)
    meta = dict(manifest(model), steps=0, positions=0, state_sha256=_fingerprint(model))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(dict(meta=meta, weights=model.state_dict()), f)
    return meta


def load_initial(path, arm, *, seed=1701, gain=1.0, device="cpu", rotate=False, size="2M"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = scratch(arm, seed, gain, rotate=rotate, design=checkpoint_design(payload["meta"]), size=size)
    expected = dict(manifest(model), steps=0, positions=0, state_sha256=_fingerprint(model))
    if payload.keys() != {"meta", "weights"} or payload["meta"] != expected:
        raise ValueError("Wrong variant or initialization")
    model.load_state_dict(payload["weights"], strict=True)
    if _fingerprint(model) != expected["state_sha256"]:
        raise ValueError("Not a pristine scratch checkpoint")
    return model.to(device)


class Joint:
    def __init__(self, model, *, envelope=False):
        if model.core._merged_entry_weights is not None:
            raise ValueError("Unmerge before joint training")
        self.model = model.train()
        plan = Pilot()
        self.schedule = WSDSchedule(plan.updates, plan.wsd[0], plan.wsd[2], plan.wsd[3])
        self.ema = CooldownEMA(model, start_step=self.schedule.decay_start_step, decay=plan.ema)
        self.optimizer = HybridMuonAdamW(model, lr=plan.lr, weight_decay=plan.decay, new_branch=model.cell)
        self.updates = self.positions = 0
        self.stream = ""
        self.envelope = Envelope() if envelope else None
        self.committed = True

    def update(self, deliveries, loops):
        if not self.committed or not deliveries or self.updates >= self.schedule.total_steps:
            raise ValueError("Invalid joint update")
        self.committed = False
        opt, model = self.optimizer, self.model
        opt.zero_grad()
        opt.set_lr_multiplier(self.schedule.lr_multiplier(self.updates))
        count, losses, events = 0, [], 0
        products = []
        handle = None
        if model.arm == "BACA":

            def collect(module, args, result):
                products.append(result.product.detach())

            handle = model.cell.register_forward_hook(collect)
        try:
            for data in deliveries:
                stats = data.prepared.stats
                if stats["fixture"] or stats["physical"] != len(data.rows) * 1024:
                    raise ValueError("Ineligible delivery")
                loss, metrics = development_loss(model, data, loops)
                (loss / len(deliveries)).backward()
                losses.append(float(loss.detach()))
                events += metrics.get("completed_events", 0)
                count += stats["physical"]
        finally:
            if handle:
                handle.remove()
        branch = [p.grad for p in model.cell.parameters() if p.grad is not None] if model.cell else []
        norm = float(torch.cat([g.flatten() for g in branch]).norm()) if branch else 0.0
        factor = self.envelope.factor(norm) if self.envelope else 1.0
        for grad in branch:
            grad.mul_(factor)
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if products:
            model.calibration = Calibration.fit(torch.stack(products))
        opt.step()
        if model.design:
            with torch.no_grad():
                model.exit_gate.clamp_(0.0, 1.0)
        model.clamp_null_mem_bias()
        self.ema.update(model, step=self.updates)
        if self.envelope:
            self.envelope.history.append(norm)
        self.positions += count
        self.stream = digest([self.stream, loops, [d.fingerprint for d in deliveries]])
        self.updates += 1
        self.committed = True
        return dict(
            loss=sum(losses) / len(losses),
            positions=count,
            events=events,
            branch_norm=norm,
            factor=factor,
            gradient_norm=float(total),
            stream=self.stream,
        )

    def save(self, path):
        if not self.committed:
            raise ValueError("Uncommitted update")
        model = self.model
        state = dict(
            meta=manifest(model),
            weights=model.state_dict(),
            weights_hash=_fingerprint(model),
            optimizer=self.optimizer.state_dict(),
            ema=self.ema.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
            updates=self.updates,
            positions=self.positions,
            stream=self.stream,
            calibration=asdict(model.calibration) if model.calibration else None,
            envelope=self.envelope.history if self.envelope else None,
        )
        with path.open("xb") as f:
            torch.save(state, f)

    @classmethod
    def restore(cls, path, *, arm, stream, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["meta"]
        model = scratch(
            arm,
            meta["seed"],
            meta["initial_gain"],
            rotate=meta["tier"].endswith("-ROT"),
            design=checkpoint_design(meta),
            size="6M" if meta["tier"].startswith(BALANCED_6M.tier) else "2M",
        )
        if meta != manifest(model) or state["stream"] != stream or state["positions"] % 1024:
            raise ValueError("Wrong joint checkpoint or stream cursor")
        model.load_state_dict(state["weights"], strict=True)
        if _fingerprint(model) != state["weights_hash"]:
            raise ValueError("Damaged checkpoint")
        model.to(device)
        obj = cls(model, envelope=state["envelope"] is not None)
        obj.optimizer.load_state_dict(state["optimizer"])
        obj.ema.load_state_dict(state["ema"], device=device)
        obj.updates, obj.positions, obj.stream = state["updates"], state["positions"], stream
        if obj.envelope:
            obj.envelope.history = state["envelope"]
        if state["calibration"]:
            model.calibration = Calibration(**state["calibration"])
        torch.set_rng_state(state["rng"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"], device=device)
        return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Initialize a new research checkpoint without training")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", choices=("2M", "6M"), default="2M")
    parser.add_argument("--arm", choices=EXTRA, default="BACA")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--gain", type=float, choices=(1.0, 0.125), default=1.0)
    parser.add_argument("--rotate", action="store_true", help="Optional fixed quarter-turn readout control")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v3", choices=("A", "B", "C", "D"), help="Opt-in BACA v3 comparison")
    versions.add_argument("--v4", action="store_true", help="Opt-in BACA v4 with transient evidence binding")
    versions.add_argument("--v418", action="store_true", help="Enable private adaptive subject revision")
    versions.add_argument("--v417", action="store_true", help="Mix selected evidence into output probabilities")
    versions.add_argument("--v416", choices=("A", "B", "C"), help="Select from persistent pass candidates")
    versions.add_argument("--v415", action="store_true", help="Learn relation codes and walk visible records")
    versions.add_argument("--v414", action="store_true", help="Protect subject-specific liquid writes")
    versions.add_argument("--v413", action="store_true", help="Factorized dendritic evidence routing")
    versions.add_argument("--v412", action="store_true", help="Compound keys, record routing and controlled drive")
    versions.add_argument("--v41", action="store_true", help="Action addressing and learned path copying")
    parser.add_argument("--learned-pool", action="store_true", help="Use a learned matrix key pooling vector")
    args = parser.parse_args()
    if args.learned_pool and not args.v4 and args.v3 not in ("B", "C", "D"):
        parser.error("Learned address pooling requires a v3 matrix")
    design = V3(variant=args.v3, learned_pool=args.learned_pool) if args.v3 else DEFAULT
    if args.v418:
        design = V418()
    if args.v417:
        design = V417()
    if args.v416:
        design = V416(readout=args.v416)
    if args.v415:
        design = V415()
    if args.v414:
        design = V414()
    if args.v413:
        design = V413()
    if args.v412:
        design = V412()
    if args.v41:
        design = V41()
    if args.v4:
        design = V4(learned_pool=args.learned_pool)
    print(
        json.dumps(
            initialize(
                args.output,
                args.tokenizer,
                args.arm,
                seed=args.seed,
                gain=args.gain,
                rotate=args.rotate,
                design=design,
                size=args.size,
            ),
            indent=2,
        )
    )
