"""Opt-in hidden updates and selective vocabulary recomputation for research (#60, #62)."""

import math

import torch
from torch.nn import functional as F

from dev_slm.model.layers import checkpointed_mtp_ce_loss
from dev_slm.train.optim import HybridMuonAdamW


class ColumnUpdate(torch.optim.Optimizer):
    """SCALE-inspired output-axis normalization. Match a target RMS of 0.2 for nonzero columns."""

    def __init__(self, params, lr, weight_decay):
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Invalid column hyperparameters")
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        if any(p.ndim != 2 or p.dtype != torch.float32 for group in self.param_groups for p in group["params"]):
            raise ValueError("Expected FP32 hidden matrices")

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                u = g / g.norm(dim=0, keepdim=True).clamp_min(1e-8)
                if group["weight_decay"]:
                    # Same cautious decay rule as the control, evaluated before updating p.
                    p.addcmul_(p, (u * p > 0).to(p.dtype), value=-lr * group["weight_decay"])
                p.add_(u, alpha=-lr * 0.2 * math.sqrt(p.shape[0]))


class SelectiveHybrid(HybridMuonAdamW):
    """Keep NorMuon on protected matrices. All optimizers share the global clip and schedule."""

    def __init__(self, model, lr, scope):
        super().__init__(model, lr=lr, weight_decay=0.1, new_branch=model.cell)
        if scope == "outer":
            eligible = model.prelude.muon_parameters() + model.coda.muon_parameters()
        elif scope == "ff":
            eligible = [
                p
                for block in (model.prelude, model.core, model.coda)
                for layer in (block.w_gate, block.w_up, block.w_down)
                for p in layer.parameters()
            ]
        else:
            raise ValueError("Unknown column scope")
        ids = {id(p) for p in eligible}
        (group,) = self.muon.param_groups
        if len(ids) != len(eligible) or not ids < {id(p) for p in group["params"]}:
            raise ValueError("Expected a strict hidden subset")
        group["params"] = [p for p in group["params"] if id(p) not in ids]
        self.columns = ColumnUpdate(eligible, lr, weight_decay=0.1)
        self.param_counts["columns"] = sum(p.numel() for p in eligible)
        self.param_counts["muon"] -= self.param_counts["columns"]
        self.scope = scope

    def step(self):
        super().step()
        self.columns.step()

    def set_lr_multiplier(self, mult):
        super().set_lr_multiplier(mult)
        self.columns.param_groups[0]["lr"] = self.muon_base_lr * mult

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none)
        self.columns.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(**super().state_dict(), columns=self.columns.state_dict(), scope=self.scope)

    def load_state_dict(self, state):
        if state.get("scope") != self.scope:
            raise ValueError("Column scope mismatch")
        super().load_state_dict(state)
        self.columns.load_state_dict(state["columns"])


def optimizer(model, lr, *, columns, scope="all"):
    """Reuse the existing parameter partition, WSD multiplier and AdamW implementation."""
    if scope != "all":
        if not columns:
            raise ValueError("Column scope requires column updates")
        return SelectiveHybrid(model, lr, scope)
    opt = HybridMuonAdamW(model, lr=lr, weight_decay=0.1, new_branch=model.cell)
    if columns:
        matrices = [p for group in opt.muon.param_groups for p in group["params"]]
        opt.muon = ColumnUpdate(matrices, opt.muon_base_lr, weight_decay=0.1)
    return opt


def vocabulary_loss(model, hidden, labels, chunk_tokens=4096):
    """Mean next-token CE for fully labeled story windows. Zero disables slicing."""
    if chunk_tokens < 0 or labels.shape != hidden.shape[:2] or not labels.numel():
        raise ValueError("Invalid vocabulary loss shape or threshold")
    if chunk_tokens and labels.numel() > chunk_tokens:
        return checkpointed_mtp_ce_loss(
            hidden, model.embedder, (), labels, chunk_tokens=chunk_tokens, use_checkpoint=True
        )[0]
    logits = model.embedder.project_logits(hidden).float()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").mean()
