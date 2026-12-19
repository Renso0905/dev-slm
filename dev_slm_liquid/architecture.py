"""Version 2 controls. Separate from the historical pilot package."""

from copy import copy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from dev_slm.model.cooperation import CooperativeBranch, ReadUpdate
from dev_slm.model.layers import TransformerBlock


@dataclass(frozen=True)
class Architecture:
    shared_depth: bool = False
    condition_anchor: bool = False
    split_carry: float = 0.0
    split_lora: bool = False
    sensory_only: bool = False
    mix_features: bool = False
    channel_gate: bool = False
    cue_pool: bool = True
    soft_read: bool = True
    max_head_rms: float = 1.0

    def __post_init__(self):
        if not 0 <= self.split_carry <= 1 or not 0 < self.max_head_rms <= 100:
            raise ValueError("Invalid carry or attention bound")
        for flag in (
            self.shared_depth,
            self.condition_anchor,
            self.split_lora,
            self.cue_pool,
            self.soft_read,
            self.sensory_only,
            self.mix_features,
            self.channel_gate,
        ):
            if type(flag) is not bool:
                raise ValueError("Expected boolean architecture flags")


DEFAULT = Architecture()


def bound_heads(x, width, maximum):
    """Cap each gated head independently before the output projection. Preserve null reads."""
    heads = x.unflatten(-1, (-1, width)).float()
    scale = (heads.square().mean(-1, keepdim=True) / maximum**2).clamp_min(1).rsqrt()
    return (heads * scale).flatten(-2).to(x.dtype)


class DirectionalRead(ReadUpdate):
    def steer(self, query, state):
        if state.value is None:
            return query
        steered = super().steer(query, state).float()
        norm = steered.norm(dim=-1, keepdim=True)
        length = query.float().norm(dim=-1, keepdim=True)
        # Exact cancellation has no direction. Reuse the unsteered query in that case.
        corrected = steered * (length / norm.clamp_min(1e-6))
        return torch.where(norm > 1e-6, corrected, query.float()).to(query.dtype)


class MixedFeatures(CooperativeBranch):
    def interactions(self, features, gates):
        # A fixed orthogonal butterfly mixes distant channels before the existing bounded products.
        x = F.rms_norm(features.float(), (features.size(-1),), eps=1e-5)
        for width in (128, 64, 32):
            left, right = x.unflatten(-1, (-1, 2, width)).unbind(-2)
            x = (torch.stack([left + right, left - right], -2) * 2**-0.5).flatten(-3)
        return super().interactions(x.to(features.dtype), gates)


class GuardedCore(TransformerBlock):
    """Keep the same module names, cached forward and optimizer partition."""

    def __init__(self, cfg, base, design):
        super().__init__(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=cfg.lora_rank,
            relational_kv_heads=cfg.relational_kv_heads,
            relational_num_symbols=cfg.relational_num_symbols,
            scn_percent=cfg.scn_percent,
            scn_mode=cfg.scn_mode,
            read_mode=cfg.read_mode,
            use_context_gated_lora=cfg.use_context_gated_lora,
            use_gated_attention=cfg.use_gated_attention,
            use_canon_layers=cfg.use_canon_layers,
            canon_kernel_size=cfg.canon_kernel_size,
        )
        self.design = design
        self.read_update = DirectionalRead(cfg.d_model, cfg.read_mode)
        if design.mix_features:
            self.scn = MixedFeatures(cfg.d_model, cfg.scn_percent, cfg.scn_mode, d_ff=cfg.d_ff)
        weights = base.state_dict()
        if design.sensory_only:
            del weights["w_rel_sym.weight"], weights["rel_sym_bank"]
            # Preserve the original sensory slice. Only the second slice is new.
            for name in ("wv.weight", "lora_b.wv"):
                weights[name] = torch.cat((weights[name], self.state_dict()[name][cfg.head_dim :]), 0)
        self.load_state_dict(weights, strict=True)
        if design.channel_gate:
            self.channel_scale = torch.nn.Parameter(torch.zeros(cfg.d_model))

    role_bias = None

    def _compute_relational_values(self, h):
        if self.role_bias is None:
            return super()._compute_relational_values(h)
        logits = F.linear(h, self.w_rel_sym.weight.to(h.dtype))
        logits = (logits.float() + self.role_bias.float()).view(
            *h.shape[:2], self.relational_kv_heads, self.relational_num_symbols
        )
        probs = logits.softmax(-1).to(h.dtype)
        return torch.einsum("btkm,kmd->bktd", probs, self.rel_sym_bank.to(h.dtype))

    def adamw_no_decay_parameters(self):
        params = super().adamw_no_decay_parameters()
        if self.design.channel_gate:
            params.append(self.channel_scale)
        return params

    def forward_cached(self, *args, **kwargs):
        if not self.design.channel_gate:
            return super().forward_cached(*args, **kwargs)
        # A call-local view passes the pre-attention gate to wo. Avoid storing activations
        # on the live model or sharing them between checkpoint replays.
        view = copy(self)
        view._modules = self._modules.copy()
        view.head_gate = self.w_attn_gate
        view.w_attn_gate = None
        return TransformerBlock.forward_cached(view, *args, **kwargs)

    def _entry(self, name, dtype):
        r = self.lora_rank // 2
        return self.lora_scale * (self.lora_b[name][:, :r].to(dtype) @ self.lora_a[name][:r].to(dtype))

    @torch.no_grad()
    def merge_entry_lora_for_inference(self):
        if not self.design.split_lora:
            return super().merge_entry_lora_for_inference()
        self._merged_entry_weights = {
            name: getattr(self, name).weight + self._entry(name, getattr(self, name).weight.dtype)
            for name in self._LINEAR_NAMES
        }

    def _apply_linear(self, x, name, *, use_entry_lora, ctx_gate=None):
        if self.design.channel_gate and name == "wq":
            logits = F.linear(x, self.head_gate.weight.to(x.dtype)).repeat_interleave(self.head_dim, dim=-1)
            self.output_gate = (logits + x * self.channel_scale.to(x.dtype)).sigmoid()
        if name == "wo":
            if self.design.channel_gate:
                x = x * self.output_gate.to(x.dtype)
            x = bound_heads(x, self.head_dim, self.design.max_head_rms)
        if not self.design.split_lora:
            return super()._apply_linear(x, name, use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)
        weight = getattr(self, name).weight.to(x.dtype)
        if use_entry_lora:
            if self._merged_entry_weights is not None and not self.training:
                return F.linear(x, self._merged_entry_weights[name].to(x.dtype))
            return F.linear(x, weight + self._entry(name, x.dtype))
        out = F.linear(x, weight)
        if ctx_gate is not None:
            r = self.lora_rank // 2
            low = F.linear(x, self.lora_a[name][r:].to(x.dtype))
            # Each pair of context coordinates controls one of four recurrent factors.
            gate = ctx_gate.unflatten(-1, (2, r)).mean(-2)
            out = out + self.lora_scale * F.linear(low * gate, self.lora_b[name][:, r:].to(x.dtype))
        return out
