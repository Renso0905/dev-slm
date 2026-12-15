"""Muon + AdamW hybrid optimizer, WSD LR schedule, and cooldown-window EMA."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn as nn

_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315
_NS_STEPS = 5
_MUON_EPS = 1e-7


def _zeropower_via_newtonschulz(
    grad: torch.Tensor,
    ns_coefficients: tuple[float, float, float] = (_NS_A, _NS_B, _NS_C),
    ns_steps: int = _NS_STEPS,
    eps: float = _MUON_EPS,
) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization matching torch.optim.Muon."""
    a, b, c = ns_coefficients
    ortho = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho = ortho.T
    ortho.div_(ortho.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
    if grad.size(0) > grad.size(1):
        ortho = ortho.T
    return ortho


def _adjust_muon_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    a, b = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(max(1.0, float(a) / float(b)))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(float(max(a, b)))
    return lr


def _apply_decoupled_wd(
    param: torch.Tensor,
    update: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    use_cautious_wd: bool,
) -> None:
    """Apply standard or Cautious Weight Decay (CWD: decay only where (update * param) > 0)."""
    if weight_decay <= 0.0 or lr <= 0.0:
        return
    if use_cautious_wd:
        mask = (update.to(param.dtype) * param) > 0
        param.addcmul_(param, mask.to(param.dtype), value=-(lr * weight_decay))
    else:
        param.mul_(1.0 - lr * weight_decay)


class NorMuon(torch.optim.Optimizer):
    """Muon with optional neuron/row-wise second-moment EMA normalization (NorMuon) and CWD."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (_NS_A, _NS_B, _NS_C),
        eps: float = _MUON_EPS,
        ns_steps: int = _NS_STEPS,
        adjust_lr_fn: str | None = "match_rms_adamw",
        use_normuon: bool = True,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-8,
        use_cautious_wd: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not (0.0 <= normuon_beta2 < 1.0):
            raise ValueError(f"Invalid normuon_beta2: {normuon_beta2}")
        defaults: dict[str, Any] = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
            "use_normuon": use_normuon,
            "normuon_beta2": normuon_beta2,
            "normuon_eps": normuon_eps,
            "use_cautious_wd": use_cautious_wd,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"NorMuon requires strictly 2D matrices, got shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self, closure: Any = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coeffs = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            use_normuon = bool(group["use_normuon"])
            beta2 = float(group["normuon_beta2"])
            norm_eps = float(group["normuon_eps"])
            use_cwd = bool(group["use_cautious_wd"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim != 2:
                    raise ValueError(f"NorMuon gradient must be 2D, got {tuple(grad.shape)}")
                if grad.is_sparse:
                    raise RuntimeError("NorMuon does not support sparse gradients")

                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(p)
                    state["momentum_buffer"] = buf

                grad_t = grad.to(buf.dtype)
                buf.lerp_(grad_t, 1.0 - momentum)
                update = grad_t.lerp(buf, momentum) if nesterov else buf
                ortho = _zeropower_via_newtonschulz(update, ns_coeffs, ns_steps, eps)

                if use_normuon:
                    raw_step = state.get("step", 0)
                    step_int = (int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)) + 1
                    state["step"] = step_int

                    v_buf = state.get("second_momentum_buffer")
                    if v_buf is None:
                        v_buf = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)
                        state["second_momentum_buffer"] = v_buf

                    ortho_f = ortho.float()
                    row_sq = ortho_f.pow(2).mean(dim=-1, keepdim=True)
                    v_buf.lerp_(row_sq.to(v_buf.dtype), 1.0 - beta2)
                    v_hat = v_buf.float() / (1.0 - (beta2**step_int))
                    pre_norm = ortho_f.norm()
                    ortho_normed = ortho_f * torch.rsqrt(v_hat + norm_eps)
                    ortho = ortho_normed * (pre_norm / ortho_normed.norm().clamp(min=eps))

                _apply_decoupled_wd(p, ortho, lr=lr, weight_decay=weight_decay, use_cautious_wd=use_cwd)
                adjusted_lr = _adjust_muon_lr(lr, adjust_lr_fn, p.shape)
                p.add_(ortho.to(p.dtype), alpha=-adjusted_lr)

        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """AdamW with optional Cautious Weight Decay (CWD)."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        use_cautious_wd: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_cautious_wd": use_cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            use_cwd = bool(group["use_cautious_wd"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CautiousAdamW does not support sparse gradients")

                state = self.state[p]
                if "exp_avg" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                raw_step = state.get("step", 0)
                step_int = (int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)) + 1
                state["step"] = step_int

                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                grad_t = grad.to(p.dtype)

                exp_avg.lerp_(grad_t, 1.0 - float(beta1))
                exp_avg_sq.mul_(float(beta2)).addcmul_(grad_t, grad_t, value=1.0 - float(beta2))

                bias_corr1 = 1.0 - (float(beta1) ** step_int)
                bias_corr2 = 1.0 - (float(beta2) ** step_int)
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(eps)
                update = (exp_avg / bias_corr1) / denom

                _apply_decoupled_wd(p, update, lr=lr, weight_decay=weight_decay, use_cautious_wd=use_cwd)
                p.add_(update, alpha=-lr)

        return loss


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
    """Wraps NorMuon (2D hidden matrices) + CautiousAdamW (emb/LoRA/norms/gates/convs)."""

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
        new_branch: nn.Module | None = None,
        branch_lr_mult: float = 1.0,
        use_normuon: bool = True,
        use_cautious_wd: bool = True,
        normuon_beta2: float = 0.95,
    ) -> None:
        muon_params, adamw_decay, adamw_no_decay = model.parameter_groups_for_optim()
        if any(p.ndim != 2 for p in muon_params):
            raise ValueError("All Muon parameters must be strictly 2D hidden matrices.")

        self.base_lr = lr
        self.muon_base_lr = lr * muon_lr_mult
        self.use_normuon = use_normuon
        self.use_cautious_wd = use_cautious_wd
        eff_muon_wd = weight_decay if muon_weight_decay is None else muon_weight_decay

        self.muon: torch.optim.Optimizer = NorMuon(
            [{"params": muon_params}],
            lr=self.muon_base_lr,
            weight_decay=eff_muon_wd,
            momentum=muon_momentum,
            nesterov=True,
            adjust_lr_fn=muon_adjust_lr_fn,
            use_normuon=use_normuon,
            normuon_beta2=normuon_beta2,
            use_cautious_wd=use_cautious_wd,
        )
        branch_ids = {id(p) for p in new_branch.parameters()} if new_branch is not None else set()
        if not branch_ids.issubset({id(p) for p in (*adamw_decay, *adamw_no_decay)}):
            raise ValueError("All new branch parameters must belong to AdamW")
        if not math.isfinite(branch_lr_mult) or branch_lr_mult <= 0:
            raise ValueError("Expected a positive finite branch LR multiplier")
        groups = []
        for params, decay in ((adamw_decay, weight_decay), (adamw_no_decay, 0.0)):
            groups.append({"params": [p for p in params if id(p) not in branch_ids], "weight_decay": decay})
            extra = [p for p in params if id(p) in branch_ids]
            if extra:
                groups.append(dict(params=extra, weight_decay=decay, lr=lr * branch_lr_mult, lr_scale=branch_lr_mult))
        self.adamw: torch.optim.Optimizer = CautiousAdamW(
            groups,
            lr=lr,
            betas=adamw_betas,
            use_cautious_wd=use_cautious_wd,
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
            group["lr"] = self.base_lr * mult * group.get("lr_scale", 1.0)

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
