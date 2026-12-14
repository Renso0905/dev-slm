"""Muon + AdamW hybrid optimizer, WSD LR schedule, and cooldown-window EMA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn


class OptimPartitionableModel(Protocol):
    def parameter_groups_for_optim(
        self,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]: ...


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup-Stable-Decay learning rate schedule returning a multiplier in [min_lr_ratio, 1.0]."""

    total_steps: int
    warmup_steps: int
    decay_steps: int
    min_lr_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("warmup_steps and decay_steps must be >= 0")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError("warmup_steps + decay_steps must not exceed total_steps")

    @property
    def decay_start_step(self) -> int:
        return self.total_steps - self.decay_steps

    def lr_multiplier(self, step: int) -> float:
        """Compute LR multiplier at 0-based optimizer step."""
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if self.decay_steps > 0 and step >= self.decay_start_step:
            progress = min(1.0, float(step - self.decay_start_step) / float(max(1, self.decay_steps)))
            # Smooth cosine cooldown down to min_lr_ratio.
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        return 1.0


class HybridMuonAdamW:
    """Wraps native torch.optim.Muon (2D hidden matrices) + torch.optim.AdamW (emb/LoRA/norms/gates)."""

    def __init__(
        self,
        model: OptimPartitionableModel,
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        muon_lr_mult: float = 1.0,
        muon_weight_decay: float | None = None,
        muon_momentum: float = 0.95,
        muon_adjust_lr_fn: str = "match_rms_adamw",
        adamw_betas: tuple[float, float] = (0.9, 0.95),
    ) -> None:
        muon_params, adamw_decay, adamw_no_decay = model.parameter_groups_for_optim()
        if any(p.ndim != 2 for p in muon_params):
            raise ValueError("All Muon parameters must be strictly 2D hidden matrices.")

        self.base_lr = lr
        self.muon_base_lr = lr * muon_lr_mult
        eff_muon_wd = weight_decay if muon_weight_decay is None else muon_weight_decay

        self.muon = torch.optim.Muon(
            muon_params,
            lr=self.muon_base_lr,
            weight_decay=eff_muon_wd,
            momentum=muon_momentum,
            nesterov=True,
            adjust_lr_fn=muon_adjust_lr_fn,
        )
        self.adamw = torch.optim.AdamW(
            [
                {"params": adamw_decay, "weight_decay": weight_decay},
                {"params": adamw_no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=adamw_betas,
        )
        self.param_counts = {
            "muon": sum(p.numel() for p in muon_params),
            "adamw_decay": sum(p.numel() for p in adamw_decay),
            "adamw_no_decay": sum(p.numel() for p in adamw_no_decay),
        }

    def set_lr_multiplier(self, mult: float) -> None:
        for group in self.muon.param_groups:
            group["lr"] = self.muon_base_lr * mult
        for group in self.adamw.param_groups:
            group["lr"] = self.base_lr * mult

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def state_dict(self) -> dict[str, object]:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.muon.load_state_dict(state["muon"])  # type: ignore[arg-type]
        self.adamw.load_state_dict(state["adamw"])  # type: ignore[arg-type]


class CooldownEMA:
    """Exponential Moving Average activated strictly during the final WSD decay window."""

    def __init__(self, model: nn.Module, *, start_step: int, decay: float = 0.995) -> None:
        self.start_step = start_step
        self.decay = decay
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {}

    def update(self, model: nn.Module, *, step: int) -> None:
        if step < self.start_step:
            return
        with torch.no_grad():
            if not self.shadow:
                self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                self.num_updates = 1
                return
            self.num_updates += 1
            eff_decay = min(self.decay, float(self.num_updates - 1) / float(self.num_updates))
            for k, v in model.state_dict().items():
                if k in self.shadow and v.is_floating_point():
                    self.shadow[k].lerp_(v.detach().float(), 1.0 - eff_decay)

    def apply_to(self, model: nn.Module) -> None:
        """Load averaged shadow weights into model (no-op if cooldown never started)."""
        if not self.shadow:
            return
        with torch.no_grad():
            state = model.state_dict()
            for k, v in self.shadow.items():
                if k in state:
                    state[k].copy_(v.to(device=state[k].device, dtype=state[k].dtype))

    def state_dict(self) -> dict[str, object]:
        return {
            "start_step": self.start_step,
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, object], *, device: torch.device | str | None = None) -> None:
        self.start_step = int(state["start_step"])  # type: ignore[arg-type]
        self.decay = float(state["decay"])  # type: ignore[arg-type]
        self.num_updates = int(state["num_updates"])  # type: ignore[arg-type]
        raw_shadow = state.get("shadow", {})
        assert isinstance(raw_shadow, dict)
        self.shadow = {
            str(k): (v.to(device=device) if device is not None else v.clone()) for k, v in raw_shadow.items()
        }
