"""Versioned v7.7 runtime. Nothing in this module launches a fit."""

import random
from dataclasses import asdict

import torch

from dev_slm.memory.library import tokenizer_id
from dev_slm_liquid.v7.session import BACKEND
from dev_slm_liquid.v7.spec import PIN
from dev_slm_liquid.v7.train import Trainer as Optimizer

from .curriculum import acquisition_groups, readiness, upgrade
from .model import V77
from .spec import SCHEMA, Options, Spec


class Trainer(Optimizer):
    def __init__(self, model, lr=1e-4, *, tokenizer=None, boost=False, protect_reader=False):
        if not isinstance(model, V77):
            raise TypeError("Expected v7.7")
        if model.spec.vocab == 8192 and (tokenizer is None or tokenizer_id(tokenizer) != BACKEND):
            raise ValueError("Pinned tokenizer required for text and memory")
        if protect_reader:
            acquisition_groups(model, lr, protect_reader=True)
            model.executive.requires_grad_(True)
        super().__init__(model, lr)
        self.boost = boost
        self.lr = lr
        if boost:
            group = self.opts[1].param_groups[0]
            selected = set(model.matcher.parameters())
            group["params"] = [p for p in group["params"] if p not in selected]
            self.opts[1].add_param_group(
                dict(params=list(model.matcher.parameters()), lr=2 * lr, weight_decay=0.0, multiplier=2)
            )
        self.tokenizer = tokenizer
        self.targets = 0
        self.stream_identity = None
        self.model.train()

    def microbatch(self, episodes, options=None):
        rows = list(episodes)
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("Pending gradients")
        count = sum(int((targets != -100).sum()) for _, targets, _, _ in rows)
        if not count:
            raise ValueError("No scored targets")
        settings = Options(explore=True, cursor=self.step) if options is None else upgrade(options)
        total = 0.0
        self.candidates = []
        for ids, targets, boundary, book in rows:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                result = self.model(ids, boundary, book, settings, tokenizer=self.tokenizer)
                self.candidates.append(tuple((t["fetched"], t["packed"]) for t in result.trace))
                loss = self.model.loss(result, targets) * ((targets != -100).sum() / count)
            loss.backward()
            total += float(loss.detach())
            self.positions += len(ids)
        self.targets += count
        return total

    def developmental_batch(self, stream, *, panel=()):
        """Prepare, schedule and backpropagate one batch. Only update() changes weights."""
        if self.stream_identity not in (None, stream.identity):
            raise ValueError("Development stream changed")
        if (self.positions, self.targets) != (self.step * stream.positions, self.step * stream.targets):
            raise ValueError("Cursor and token ledger disagree")
        phase, rows = stream.batch(self.step, self.model.initial.device)
        if (sum(len(x) for x, _, _, _ in rows), sum(int((y != -100).sum()) for _, y, _, _ in rows)) != (
            stream.positions,
            stream.targets,
        ):
            raise ValueError("Training ledger mismatch")
        score = readiness(self.model, panel, self.tokenizer, phase.options) if phase.readiness else None
        lr = stream.rate(self.step) * self.lr
        for opt in self.opts:
            for group in opt.param_groups:
                group["lr"] = lr * group.get("multiplier", 1)
        loss = self.microbatch(rows, phase.options)
        self.stream_identity = stream.identity
        return dict(
            loss=loss,
            lr=lr,
            positions=stream.positions,
            targets=stream.targets,
            identity=stream.identity,
            options=asdict(phase.options),
            remapped=phase.remap_pairs,
            readiness=score,
            step=self.step,
        )

    def save(self, path, version, cursor):
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("Checkpoint only at a complete boundary")
        state = dict(
            stream_identity=self.stream_identity,
            boost=self.boost,
            lr=self.lr,
            schema=SCHEMA + "-runtime",
            tokenizer=PIN,
            spec=asdict(self.model.spec),
            version=version,
            weights=self.model.state_dict(),
            ema=self.ema,
            opts=[o.state_dict() for o in self.opts],
            frozen=[n for n, p in self.model.named_parameters() if not p.requires_grad],
            step=self.step,
            positions=self.positions,
            targets=self.targets,
            cursor=cursor,
            python=random.getstate(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(self.model.initial.device) if self.model.initial.is_cuda else None,
        )
        tmp = path.with_suffix(path.suffix + ".partial")
        with tmp.open("xb") as f:
            torch.save(state, f)
        tmp.replace(path)

    @classmethod
    def load(cls, path, version, device="cpu", *, tokenizer=None):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["schema"], state["tokenizer"], state["version"]) != (SCHEMA + "-runtime", PIN, version):
            raise ValueError("Checkpoint identity mismatch")
        model = V77.scratch(Spec(**state["spec"]))
        model.load_state_dict(state["weights"], strict=True)
        for name in state["frozen"]:
            model.get_parameter(name).requires_grad_(False)
        trainer = cls(model.to(device), state["lr"], tokenizer=tokenizer, boost=state["boost"])
        for opt, saved in zip(trainer.opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        for dest, source in zip(trainer.ema, state["ema"], strict=True):
            dest.copy_(source)
        trainer.stream_identity = state.get("stream_identity")
        trainer.step, trainer.positions, trainer.targets = state["step"], state["positions"], state["targets"]
        random.setstate(state["python"])
        torch.set_rng_state(state["cpu"])
        if state["cuda"] is not None and model.initial.is_cuda:
            torch.cuda.set_rng_state(state["cuda"], model.initial.device)
        return trainer, state["cursor"]
