"""Full BPTT, split optimizer and restartable engineering probes."""

import random
from dataclasses import asdict

import torch

from .model import V7, Options
from .spec import PIN, SCHEMA, Spec


class Trainer:
    def __init__(self, model, lr=1e-4):
        self.model = model
        self.step = 0
        self.positions = 0
        matrices = []
        rest = []
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith(("core.", "coda.", "prelude.", "workspace.", "read.", "feedback.")):
                matrices.append(p)
            else:
                rest.append(p)
        self.opts = [
            torch.optim.Muon(matrices, lr=lr, adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW(rest, lr=lr, foreach=False),
        ]
        self.ema = [p.detach().clone() for p in model.parameters()]

    def microbatch(self, episodes, options=Options()):
        """Accumulate isolated variable-length episodes, normalized by the scored target count.

        Each tuple is (visible IDs, shifted targets, last prompt index, scoped book).
        The caller must supply the entire optimizer batch and call update once.
        """
        rows = list(episodes)
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("Cannot start a new batch with pending gradients")
        count = sum(int((targets != -100).sum()) for _, targets, _, _ in rows)
        if not count:
            raise ValueError("No scored targets")
        total = 0.0
        for ids, targets, boundary, book in rows:
            scale = (targets != -100).sum() / count
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                output = self.model(ids, boundary, book, options)
                loss = self.model.loss(output, targets) * scale
            loss.backward()
            total += float(loss.detach())
            self.positions += len(ids)
        return total

    @torch.no_grad()
    def update(self):
        value = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        for opt in self.opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch._foreach_lerp_(self.ema, list(self.model.parameters()), 0.01)
        self.step += 1
        return value.item()

    def save(self, path, version, cursor):
        if any(p.grad is not None for p in self.model.parameters()):
            raise ValueError("Checkpoint only after a full update")
        state = dict(
            schema=SCHEMA,
            tokenizer=PIN,
            spec=asdict(self.model.spec),
            version=version,
            weights=self.model.state_dict(),
            ema=self.ema,
            opts=[o.state_dict() for o in self.opts],
            step=self.step,
            positions=self.positions,
            cursor=cursor,
            python=random.getstate(),
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if self.model.initial.is_cuda else None,
        )
        tmp = path.with_suffix(".partial")
        torch.save(state, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, version, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["schema"], state["tokenizer"], state["version"]) != (SCHEMA, PIN, version):
            raise ValueError("Checkpoint identity mismatch")
        model = V7.scratch(Spec(**state["spec"]))
        model.load_state_dict(state["weights"])
        trainer = cls(model.to(device))
        for opt, saved in zip(trainer.opts, state["opts"], strict=True):
            opt.load_state_dict(saved)
        for dest, source in zip(trainer.ema, state["ema"], strict=True):
            dest.copy_(source)
        trainer.step = state["step"]
        trainer.positions = state["positions"]
        random.setstate(state["python"])
        torch.set_rng_state(state["cpu"])
        if state["cuda"] is not None and model.initial.is_cuda:
            torch.cuda.set_rng_state(state["cuda"])
        return trainer, state["cursor"]
