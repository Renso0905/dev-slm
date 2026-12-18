"""Core micro-architecture layers hardened for native Windows RTX 3080 (torch 2.9+cu130)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from dev_slm.model.cooperation import CooperativeBranch, ReadState, make_read_update

IGNORE_INDEX = -100


class FastRMSNorm(nn.Module):
    """RMSNorm keeping fp32 master weight while casting weight.to(x.dtype) for fused CUDA kernel."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


class RotaryEmbedding(nn.Module):
    """1D Partial/Full Rotary Position Embedding (pRoPE) supporting KV-cache offsets."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 1024,
        theta: float = 10000.0,
        rope_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        rotary_dim = int(round(head_dim * rope_fraction))
        if rotary_dim < 2 or rotary_dim > head_dim or (rotary_dim % 2 != 0):
            raise ValueError(f"rotary_dim must be even in [2, {head_dim}], got {rotary_dim}")
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.rope_fraction = rope_fraction
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def get_cos_sin(
        self, seq_len: int, offset: int = 0, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = offset + seq_len
        if need > self.cos_cached.shape[0]:
            self._build_cache(need)
        cos = self.cos_cached[offset:need].to(dtype=dtype)
        sin = self.sin_cached[offset:need].to(dtype=dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply full or partial rotary embedding (pRoPE) to [B, H, T, Dh] using [T, Dr/2] cos/sin."""
    rotary_dim = cos.shape[-1] * 2
    head_dim = x.shape[-1]
    if rotary_dim == head_dim:
        x_rot = x
        x_pass = None
    else:
        x_rot = x[..., :rotary_dim]
        x_pass = x[..., rotary_dim:]

    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    if x_pass is None:
        return rotated
    return torch.cat((rotated, x_pass), dim=-1)


def expand_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Explicit GQA K/V expansion (never pass enable_gqa=True to EFFICIENT_ATTENTION on Windows)."""
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return x.unsqueeze(2).expand(bsz, n_kv, n_rep, seq_len, head_dim).reshape(bsz, n_kv * n_rep, seq_len, head_dim)


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Dispatch to SDPBackend.EFFICIENT_ATTENTION on CUDA (and default math on CPU)."""
    if q.is_cuda:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)


def build_causal_offset_mask(q_len: int, k_len: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build [1, 1, Q, K] additive mask when Q > 1 attends into cached K > Q causally."""
    past_len = k_len - q_len
    q_idx = torch.arange(q_len, device=device)[:, None] + past_len
    k_idx = torch.arange(k_len, device=device)[None, :]
    allow = k_idx <= q_idx
    return torch.where(allow, 0.0, float("-inf")).to(dtype=dtype).view(1, 1, q_len, k_len)


def allow_mask_to_additive(allow_mask: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    """Convert boolean [T, T] or [B, 1, T, T] allow-mask to additive float mask (0.0 / -inf)."""
    if allow_mask.ndim == 2:
        allow_mask = allow_mask.unsqueeze(0).unsqueeze(0)
    elif allow_mask.ndim == 3:
        allow_mask = allow_mask.unsqueeze(1)
    return torch.where(allow_mask, 0.0, float("-inf")).to(dtype=dtype)


class TiedFactorizedEmbedding(nn.Module):
    """Tied V x d_emb embedding + d_emb -> d_model projection + RMSNorm_emb + scalar logit_gain."""

    def __init__(self, vocab_size: int, d_emb: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_emb = d_emb
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_emb)
        self.p_in = nn.Linear(d_emb, d_model, bias=False)
        self.emb_norm = FastRMSNorm(d_model)
        self.logit_gain = nn.Parameter(torch.ones(1))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.emb.weight, mean=0.0, std=1.0 / math.sqrt(self.d_emb))
        nn.init.normal_(self.p_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_emb))

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.emb_norm(self.p_in(self.emb(input_ids)))

    def project_logits(self, hidden: torch.Tensor, proj_weight: torch.Tensor | None = None) -> torch.Tensor:
        """Project [..., d_model] hidden states to [..., V] logits via tied P^T (or MTP proj) and E^T."""
        if proj_weight is None:
            z = F.linear(hidden, self.p_in.weight.t().to(hidden.dtype))
        else:
            z = F.linear(hidden, proj_weight.to(hidden.dtype))
        logits = F.linear(z, self.emb.weight.to(z.dtype))
        return logits * self.logit_gain.to(logits.dtype)


class TransformerBlock(nn.Module):
    """Split-weight GQA + QK-Norm + pRoPE + SwiGLU block with optional Entry/Gated LoRA, Rel-KV, G1 Gate & Canon."""

    _LINEAR_NAMES: tuple[str, ...] = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")

    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        n_q_heads: int,
        n_kv_heads: int,
        head_dim: int = 64,
        lora_rank: int = 0,
        relational_kv_heads: int = 0,
        relational_num_symbols: int = 32,
        use_context_gated_lora: bool = False,
        use_gated_attention: bool = False,
        use_canon_layers: bool = False,
        full_canon: bool = False,
        canon_kernel_size: int = 4,
        scn_percent: int = 0,
        scn_mode: str = "dynamic",
        read_mode: str = "off",
    ) -> None:
        super().__init__()
        if not (0 <= relational_kv_heads < n_kv_heads):
            raise ValueError(
                f"relational_kv_heads ({relational_kv_heads}) must satisfy 0 <= rel < n_kv_heads ({n_kv_heads})"
            )
        if use_context_gated_lora and lora_rank <= 0:
            raise ValueError("use_context_gated_lora requires lora_rank > 0")
        if use_canon_layers and canon_kernel_size < 1:
            raise ValueError(f"canon_kernel_size must be >= 1, got {canon_kernel_size}")

        self.d_model = d_model
        self.d_ff = d_ff
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.relational_kv_heads = relational_kv_heads
        self.n_sensory_kv_heads = n_kv_heads - relational_kv_heads
        self.relational_num_symbols = relational_num_symbols
        self.head_dim = head_dim
        self.n_rep = n_q_heads // n_kv_heads
        self.lora_rank = lora_rank
        self.lora_scale = 1.0
        self.use_context_gated_lora = use_context_gated_lora
        self.use_gated_attention = use_gated_attention
        self.use_canon_layers = use_canon_layers
        self.canon_kernel_size = canon_kernel_size
        self.canon_b = self.canon_d = None
        if full_canon and not use_canon_layers:
            raise ValueError("Full Canon requires Canon-A and Canon-C")
        if full_canon:
            width = (n_q_heads + n_kv_heads + self.n_sensory_kv_heads) * head_dim
            self.canon_b = nn.Conv1d(width, width, canon_kernel_size, groups=width, bias=False)
            self.canon_d = nn.Conv1d(2 * d_ff, 2 * d_ff, canon_kernel_size, groups=2 * d_ff, bias=False)
            for conv in (self.canon_b, self.canon_d):
                nn.init.normal_(conv.weight, std=0.02 / math.sqrt(canon_kernel_size))

        self.n1 = FastRMSNorm(d_model)
        self.q_norm = FastRMSNorm(head_dim)
        self.k_norm = FastRMSNorm(head_dim)

        # Keep Q, K, V and Gate, Up strictly split for clean Muon Newton-Schulz orthogonalization.
        self.wq = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, self.n_sensory_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_q_heads * head_dim, d_model, bias=False)

        # Optional G1 Headwise Gated Attention (Qwen, NeurIPS 2025): query-dependent per-head sigmoid gate.
        if use_gated_attention:
            self.w_attn_gate: nn.Linear | None = nn.Linear(d_model, n_q_heads, bias=False)
            nn.init.normal_(self.w_attn_gate.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        else:
            self.w_attn_gate = None

        # Optional SDPA-safe Role-Bottleneck Relational KV Head(s):
        # projects tokens through a low-rank discrete symbol simplex (V_0 sensory mixing strictly excluded).
        if relational_kv_heads > 0:
            self.w_rel_sym: nn.Linear | None = nn.Linear(
                d_model, relational_kv_heads * relational_num_symbols, bias=False
            )
            self.rel_sym_bank: nn.Parameter | None = nn.Parameter(
                torch.randn(relational_kv_heads, relational_num_symbols, head_dim) * (1.0 / math.sqrt(head_dim))
            )
            nn.init.normal_(self.w_rel_sym.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        else:
            self.w_rel_sym = None
            self.rel_sym_bank = None

        self.n2 = FastRMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        # Optional Canon-A & Canon-C causal 1D depthwise convs (near-zero init -> identity residual at step 0).
        if use_canon_layers:
            self.canon_a: nn.Conv1d | None = nn.Conv1d(
                d_model, d_model, kernel_size=canon_kernel_size, groups=d_model, bias=False
            )
            self.canon_c: nn.Conv1d | None = nn.Conv1d(
                d_model, d_model, kernel_size=canon_kernel_size, groups=d_model, bias=False
            )
            conv_std = 0.02 / math.sqrt(canon_kernel_size)
            nn.init.normal_(self.canon_a.weight, mean=0.0, std=conv_std)
            nn.init.normal_(self.canon_c.weight, mean=0.0, std=conv_std)
        else:
            self.canon_a = None
            self.canon_c = None

        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self._merged_entry_weights: dict[str, torch.Tensor] | None = None
        if lora_rank > 0:
            for name in self._LINEAR_NAMES:
                lin: nn.Linear = getattr(self, name)
                a = nn.Parameter(torch.empty(lora_rank, lin.in_features))
                b = nn.Parameter(torch.zeros(lin.out_features, lora_rank))
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.lora_a[name] = a
                self.lora_b[name] = b

        # Optional token-causal Context-Gated Diagonal LoRA hyper-gate for Loops 2..R.
        if use_context_gated_lora:
            self.w_ctx_gate: nn.Linear | None = nn.Linear(d_model, lora_rank, bias=False)
            nn.init.normal_(self.w_ctx_gate.weight, mean=0.0, std=0.02 / math.sqrt(d_model))
        else:
            self.w_ctx_gate = None

        self._init_weights()
        self.scn = CooperativeBranch(d_model, scn_percent, scn_mode, d_ff=d_ff) if scn_percent else None
        self.read_update = make_read_update(d_model, read_mode) if read_mode != "off" else None

    def _init_weights(self) -> None:
        for name in self._LINEAR_NAMES:
            lin: nn.Linear = getattr(self, name)
            std = 1.0 / math.sqrt(lin.in_features)
            if name in ("wo", "w_down"):
                std *= 0.5
            nn.init.normal_(lin.weight, mean=0.0, std=std)

    def muon_parameters(self) -> list[nn.Parameter]:
        """Full-rank 2D hidden matrices eligible for torch.optim.Muon."""
        return [getattr(self, name).weight for name in self._LINEAR_NAMES]

    def adamw_decay_parameters(self) -> list[nn.Parameter]:
        """Low-rank LoRA, gates, and relational symbol bank weights (optimized by AdamW, not Muon)."""
        params: list[nn.Parameter] = []
        if self.lora_rank > 0:
            params.extend(self.lora_a.values())
            params.extend(self.lora_b.values())
        if self.w_attn_gate is not None:
            params.append(self.w_attn_gate.weight)
        if self.w_ctx_gate is not None:
            params.append(self.w_ctx_gate.weight)
        if self.w_rel_sym is not None:
            params.append(self.w_rel_sym.weight)
        if self.rel_sym_bank is not None:
            params.append(self.rel_sym_bank)
        if self.scn is not None:
            params.extend(p for p in self.scn.parameters() if p.ndim == 2)
        if self.read_update is not None:
            params.extend(self.read_update.parameters())
        return params

    def adamw_no_decay_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [self.n1.weight, self.q_norm.weight, self.k_norm.weight, self.n2.weight]
        if self.scn is not None:
            params.extend(p for p in self.scn.parameters() if p.ndim == 1)
        for conv in (self.canon_a, self.canon_b, self.canon_c, self.canon_d):
            if conv is not None:
                params.append(conv.weight)
        return params

    def merge_entry_lora_for_inference(self) -> None:
        """Pre-merge W_entry = W_core + ΔW_entry into static buffers for zero Loop-1 inference LoRA cost."""
        if self.lora_rank <= 0:
            return
        with torch.no_grad():
            self._merged_entry_weights = {
                name: getattr(self, name).weight + self.lora_scale * (self.lora_b[name] @ self.lora_a[name])
                for name in self._LINEAR_NAMES
            }

    def unmerge_entry_lora(self) -> None:
        self._merged_entry_weights = None

    def _apply_linear(
        self,
        x: torch.Tensor,
        name: str,
        *,
        use_entry_lora: bool,
        ctx_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_w: torch.Tensor = getattr(self, name).weight
        if self.lora_rank <= 0:
            return F.linear(x, base_w.to(x.dtype))
        if use_entry_lora:
            if self._merged_entry_weights is not None and not self.training:
                return F.linear(x, self._merged_entry_weights[name].to(x.dtype))
            delta = self.lora_scale * (self.lora_b[name].to(x.dtype) @ self.lora_a[name].to(x.dtype))
            return F.linear(x, base_w.to(x.dtype) + delta)
        out = F.linear(x, base_w.to(x.dtype))
        if ctx_gate is not None:
            # Causal per-token diagonal LoRA modulation: B @ diag(g_t) @ A @ x_t.
            low = F.linear(x, self.lora_a[name].to(x.dtype)) * ctx_gate
            out = out + F.linear(low, self.lora_b[name].to(x.dtype))
        return out

    def _compute_relational_values(self, h: torch.Tensor) -> torch.Tensor:
        """Compute [B, rel_kv, T, head_dim] symbolic role values from discrete simplex bottleneck."""
        assert self.w_rel_sym is not None and self.rel_sym_bank is not None
        bsz, seq_len, _ = h.shape
        sym_logits = F.linear(h, self.w_rel_sym.weight.to(h.dtype)).view(
            bsz, seq_len, self.relational_kv_heads, self.relational_num_symbols
        )
        sym_probs = F.softmax(sym_logits.float(), dim=-1).to(h.dtype)
        # [B, T, K_rel, M] x [K_rel, M, Dh] -> [B, K_rel, T, Dh]
        return torch.einsum("btkm,kmd->bktd", sym_probs, self.rel_sym_bank.to(h.dtype))

    def project_mem_kv(
        self,
        x_ep: torch.Tensor,
        *,
        use_entry_lora: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project unique [U, L_ep, d_model] Prelude episode states into NoPE QK-Norm K and V once."""
        u_count, ep_len, _ = x_ep.shape
        h = self.n1(x_ep)
        k_nope = self.k_norm(
            self._apply_linear(h, "wk", use_entry_lora=use_entry_lora).view(
                u_count, ep_len, self.n_kv_heads, self.head_dim
            )
        )
        v_sens = self._apply_linear(h, "wv", use_entry_lora=use_entry_lora).view(
            u_count, ep_len, self.n_sensory_kv_heads, self.head_dim
        )
        if self.relational_kv_heads > 0:
            v_rel = self._compute_relational_values(h).transpose(1, 2)  # [U, L_ep, rel_kv, Dh]
            v_ep = torch.cat([v_sens, v_rel], dim=2)
        else:
            v_ep = v_sens
        return k_nope, v_ep

    def _apply_canon(
        self,
        x: torch.Tensor,
        conv: nn.Conv1d | None,
        *,
        past_state: torch.Tensor | None = None,
        use_cache: bool = False,
        token_mask: torch.Tensor | None = None,
        conv_end_pos: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply causal 1D depthwise Canon residual `x + conv(x)` with optional rolling [B, D, K-1] cache & mask."""
        if conv is None:
            return x, None
        bsz = x.shape[0]
        k = self.canon_kernel_size
        mask_col = token_mask.unsqueeze(-1).to(x.dtype) if token_mask is not None else None
        x_in = x * mask_col if mask_col is not None else x
        x_t = x_in.transpose(1, 2)  # [B, D, T]

        if past_state is not None and k > 1:
            past = past_state.to(x_t.dtype)
            if past.shape[0] == 1 and bsz > 1:
                past = past.expand(bsz, -1, -1)
            x_cat = torch.cat([past, x_t], dim=2)  # [B, D, K - 1 + T]
        elif k > 1:
            x_cat = F.pad(x_t, (k - 1, 0))  # [B, D, K - 1 + T]
        else:
            x_cat = x_t

        conv_out = F.conv1d(x_cat, conv.weight.to(x_t.dtype), bias=None, padding=0, groups=conv.groups)
        out = conv_out.transpose(1, 2)
        if mask_col is not None:
            out = out * mask_col

        next_state: torch.Tensor | None = None
        if use_cache:
            if k == 1:
                next_state = torch.empty((bsz, conv.groups, 0), device=x.device, dtype=x.dtype)
            elif isinstance(conv_end_pos, torch.Tensor):
                next_state = x_cat.index_select(2, conv_end_pos).contiguous()
            elif conv_end_pos is not None:
                next_state = x_cat[:, :, conv_end_pos : conv_end_pos + (k - 1)].contiguous()
            else:
                next_state = x_cat[:, :, -(k - 1) :].contiguous()

        return x + out, next_state

    def forward_cached(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        use_entry_lora: bool = False,
        v0: torch.Tensor | None = None,
        v0_alpha: torch.Tensor | None = None,
        return_v0: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_conv: tuple[torch.Tensor, ...] | None = None,
        use_cache: bool = False,
        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        read_state: ReadState | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        token_mask: torch.Tensor | None = None,
        conv_end_pos: int | torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, ...] | None,
    ]:
        bsz, q_len, _ = x.shape
        h = self.n1(x)
        h, next_conv_a = self._apply_canon(
            h,
            self.canon_a,
            past_state=(past_conv[0] if past_conv is not None else None),
            use_cache=use_cache,
            token_mask=token_mask,
            conv_end_pos=conv_end_pos,
        )

        ctx_gate: torch.Tensor | None = None
        if not use_entry_lora and self.w_ctx_gate is not None:
            ctx_gate = 0.25 * torch.tanh(F.linear(h, self.w_ctx_gate.weight.to(h.dtype)))

        q = self._apply_linear(h, "wq", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)
        k = self._apply_linear(h, "wk", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)
        v = self._apply_linear(h, "wv", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)
        if self.canon_b is not None:
            qkv, next_conv_b = self._apply_canon(
                torch.cat((q, k, v), -1), self.canon_b,
                past_state=past_conv[2] if past_conv is not None else None,
                use_cache=use_cache, token_mask=token_mask, conv_end_pos=conv_end_pos,
            )
            q, k, v = qkv.split((q.size(-1), k.size(-1), v.size(-1)), dim=-1)
        q_nope = self.q_norm(q.view(bsz, q_len, self.n_q_heads, self.head_dim)).transpose(1, 2)
        k_nope = self.k_norm(k.view(bsz, q_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_sens = v.view(bsz, q_len, self.n_sensory_kv_heads, self.head_dim).transpose(1, 2)

        # Apply V_0 sensory residual strictly to sensory KV heads (never to relational symbolic heads).
        v_sens_mixed = v_sens
        if v0 is not None and v0_alpha is not None:
            v0_slice = v0[:, : self.n_sensory_kv_heads].to(v_sens_mixed.dtype)
            alpha = v0_alpha[: self.n_sensory_kv_heads].to(v_sens_mixed.dtype).view(1, self.n_sensory_kv_heads, 1, 1)
            v_sens_mixed = alpha * v_sens_mixed + (1.0 - alpha) * v0_slice

        if self.relational_kv_heads > 0:
            v_rel = self._compute_relational_values(h)
            v_local = torch.cat([v_sens_mixed, v_rel], dim=1)
        else:
            v_local = v_sens_mixed

        if rope_cos_sin is not None:
            cos, sin = rope_cos_sin
        else:
            offset = past_kv[0].shape[2] if past_kv is not None else 0
            cos, sin = rope.get_cos_sin(q_len, offset=offset, dtype=q_nope.dtype)
        q_rope = apply_rope(q_nope, cos, sin)
        k_rope = apply_rope(k_nope, cos, sin)

        if past_kv is not None:
            k_full = torch.cat([past_kv[0].to(k_rope.dtype), k_rope], dim=2)
            v_full = torch.cat([past_kv[1].to(v_local.dtype), v_local], dim=2)
        else:
            k_full, v_full = k_rope, v_local

        present_kv = (k_full, v_full) if use_cache else None

        k_exp = expand_kv_heads(k_full, self.n_rep)
        v_exp = expand_kv_heads(v_full, self.n_rep)

        k_len = k_full.shape[2]
        eff_mask = attn_mask
        eff_causal = is_causal
        if eff_mask is not None:
            eff_mask = eff_mask.to(dtype=q_rope.dtype)
            if eff_mask.shape[0] == 1 and bsz > 1:
                eff_mask = eff_mask.expand(bsz, -1, -1, -1)
            eff_causal = False
        elif past_kv is not None:
            if q_len == 1:
                eff_causal = False
            elif is_causal:
                eff_mask = build_causal_offset_mask(q_len, k_len, device=q_rope.device, dtype=q_rope.dtype)
                eff_causal = False

        attn_out = sdpa_attention(q_rope, k_exp, v_exp, attn_mask=eff_mask, is_causal=eff_causal)

        # Optional M2/M3 Pre-RoPE Chunked [MEM] Cross-Attention with [NULL_MEM] zero-value slot.
        if mem_kv_bias is not None:
            k_mem_exp, v_mem_exp, mem_bias, chunk_size = mem_kv_bias
            if self.read_update is not None:
                if read_state is None:
                    raise ValueError("M12 requires a forward-local read state")
                q_nope = self.read_update.steer(q_nope, read_state)
            n_chunks = k_mem_exp.shape[0] // bsz
            if n_chunks == 1:
                o_mem = sdpa_attention(
                    q_nope,
                    k_mem_exp.to(q_nope.dtype),
                    v_mem_exp.to(q_nope.dtype),
                    attn_mask=mem_bias.to(q_nope.dtype),
                    is_causal=False,
                )
            else:
                padded_len = n_chunks * chunk_size
                q_pad = q_nope
                if q_len < padded_len:
                    q_pad = F.pad(q_nope, (0, 0, 0, padded_len - q_len))
                q_chunked = (
                    q_pad.transpose(1, 2)
                    .contiguous()
                    .view(bsz * n_chunks, chunk_size, self.n_q_heads, self.head_dim)
                    .transpose(1, 2)
                )
                o_chunked = sdpa_attention(
                    q_chunked,
                    k_mem_exp.to(q_chunked.dtype),
                    v_mem_exp.to(q_chunked.dtype),
                    attn_mask=mem_bias.to(q_chunked.dtype),
                    is_causal=False,
                )
                o_mem = (
                    o_chunked.transpose(1, 2)
                    .contiguous()
                    .view(bsz, padded_len, self.n_q_heads, self.head_dim)
                    .transpose(1, 2)[:, :, :q_len, :]
                )
            if self.read_update is not None and read_state is not None:
                read_state.value = self.read_update(q_nope, o_mem, read_state.value)
            attn_out = attn_out + o_mem

        attn_out = attn_out.transpose(1, 2)  # [B, T, H_q, Dh]
        if self.w_attn_gate is not None:
            attn_gate = torch.sigmoid(F.linear(h, self.w_attn_gate.weight.to(h.dtype)))
            attn_out = attn_out * attn_gate.view(bsz, q_len, self.n_q_heads, 1)
        attn_out = attn_out.contiguous().view(bsz, q_len, self.n_q_heads * self.head_dim)
        x = x + self._apply_linear(attn_out, "wo", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate)

        h2 = self.n2(x)
        h2, next_conv_c = self._apply_canon(
            h2,
            self.canon_c,
            past_state=(past_conv[1] if past_conv is not None else None),
            use_cache=use_cache,
            token_mask=token_mask,
            conv_end_pos=conv_end_pos,
        )
        ctx_gate2: torch.Tensor | None = None
        if not use_entry_lora and self.w_ctx_gate is not None:
            ctx_gate2 = 0.25 * torch.tanh(F.linear(h2, self.w_ctx_gate.weight.to(h2.dtype)))

        gate = self._apply_linear(h2, "w_gate", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate2)
        up = self._apply_linear(h2, "w_up", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate2)
        if self.canon_d is not None:
            both, next_conv_d = self._apply_canon(
                torch.cat((gate, up), -1), self.canon_d,
                past_state=past_conv[3] if past_conv is not None else None,
                use_cache=use_cache, token_mask=token_mask, conv_end_pos=conv_end_pos,
            )
            gate, up = both.chunk(2, dim=-1)
        features = F.silu(gate) * up
        x = x + self._apply_linear(features, "w_down", use_entry_lora=use_entry_lora, ctx_gate=ctx_gate2)
        if self.scn is not None:
            x = x + self.scn(h2, features)

        present_conv = (
            (next_conv_a, next_conv_c)
            if (use_cache and next_conv_a is not None and next_conv_c is not None)
            else None
        )
        if present_conv is not None and self.canon_b is not None and self.canon_d is not None:
            present_conv += (next_conv_b, next_conv_d)
        return x, (v_sens if return_v0 else None), present_kv, present_conv

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        use_entry_lora: bool = False,
        v0: torch.Tensor | None = None,
        v0_alpha: torch.Tensor | None = None,
        return_v0: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_conv: tuple[torch.Tensor, ...] | None = None,
        use_cache: bool = False,
        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        read_state: ReadState | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        token_mask: torch.Tensor | None = None,
        conv_end_pos: int | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        out, v0_out, present_kv, _ = self.forward_cached(
            x,
            rope,
            attn_mask=attn_mask,
            is_causal=is_causal,
            use_entry_lora=use_entry_lora,
            v0=v0,
            v0_alpha=v0_alpha,
            return_v0=return_v0,
            past_kv=past_kv,
            past_conv=past_conv,
            use_cache=use_cache,
            mem_kv_bias=mem_kv_bias,
            read_state=read_state,
            rope_cos_sin=rope_cos_sin,
            token_mask=token_mask,
            conv_end_pos=conv_end_pos,
        )
        return out, v0_out, present_kv


def _weighted_ce_sum_and_weight(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ref_nll: torch.Tensor | None,
    weight_floor: torch.Tensor | None,
    rho_clip: float,
    rho_excess_scale: float,
    rho_min_weight: float,
    rho_max_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (weighted_ce_sum, total_weight) over a slice for exact weight-normalized mean CE."""
    valid = targets != IGNORE_INDEX
    if ref_nll is None and weight_floor is None:
        ce_sum = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX, reduction="sum")
        return ce_sum, valid.sum().to(dtype=torch.float32)

    per_tok = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX, reduction="none")
    w = weight_floor.float() if weight_floor is not None else torch.ones_like(per_tok)
    if ref_nll is not None:
        excess = (per_tok.detach() - ref_nll.float()).clamp(min=0.0, max=rho_clip)
        w = w + rho_excess_scale * excess
    w = w.clamp(min=rho_min_weight, max=rho_max_weight).detach()
    w = torch.where(valid, w, torch.zeros_like(w))
    return (per_tok * w).sum(), w.sum().detach()


def checkpointed_mtp_ce_loss(
    hidden: torch.Tensor,
    embedder: TiedFactorizedEmbedding,
    mtp_heads: nn.ModuleList,
    ntp_labels: torch.Tensor,
    mtp_labels: torch.Tensor | None = None,
    *,
    mtp_weight: float = 0.2,
    chunk_tokens: int = 4096,
    use_checkpoint: bool = True,
    ntp_ref_nll: torch.Tensor | None = None,
    mtp_ref_nll: torch.Tensor | None = None,
    ntp_weight_floor: torch.Tensor | None = None,
    mtp_weight_floor: torch.Tensor | None = None,
    rho_clip: float = 2.0,
    rho_excess_scale: float = 0.5,
    rho_min_weight: float = 0.2,
    rho_max_weight: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute fp32 NTP + auxiliary MTP k=4 CE in checkpointed token slices (prevents VRAM spikes).

    Supports optional teacher-free Online Self-RHO-1 weighting normalized by actual total token weight:
      w_t = clip(floor_t + rho_excess_scale * clip(L_theta_t - L_ref_t, 0, rho_clip), min_w, max_w)
      L = sum(w_t * L_theta_t) / sum(w_t)
    """
    bsz, seq_len, d_model = hidden.shape
    total_tokens = bsz * seq_len
    h_flat = hidden.reshape(total_tokens, d_model)
    ntp_flat = ntp_labels.reshape(total_tokens)

    n_aux = len(mtp_heads) if (mtp_labels is not None and mtp_weight > 0.0) else 0
    mtp_flats = [mtp_labels[:, i, :].reshape(total_tokens) for i in range(n_aux)] if n_aux > 0 else []

    ntp_ref_flat = ntp_ref_nll.reshape(total_tokens) if ntp_ref_nll is not None else None
    mtp_ref_flats = (
        [mtp_ref_nll[:, i, :].reshape(total_tokens) for i in range(n_aux)]
        if (mtp_ref_nll is not None and n_aux > 0)
        else []
    )
    ntp_flr_flat = ntp_weight_floor.reshape(total_tokens) if ntp_weight_floor is not None else None
    mtp_flr_flats = (
        [mtp_weight_floor[:, i, :].reshape(total_tokens) for i in range(n_aux)]
        if (mtp_weight_floor is not None and n_aux > 0)
        else []
    )

    ntp_valid = int((ntp_flat != IGNORE_INDEX).sum().item())
    mtp_valids = [int((mf != IGNORE_INDEX).sum().item()) for mf in mtp_flats]

    def _slice_loss(h_s: torch.Tensor, start_idx: int, end_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ntp_s = ntp_flat[start_idx:end_idx]
        zero = torch.zeros((), device=h_s.device, dtype=torch.float32)
        sums: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        if ntp_valid > 0 and bool((ntp_s != IGNORE_INDEX).any().item()):
            logits0 = embedder.project_logits(h_s).float()
            s0, w0 = _weighted_ce_sum_and_weight(
                logits0,
                ntp_s,
                ref_nll=ntp_ref_flat[start_idx:end_idx] if ntp_ref_flat is not None else None,
                weight_floor=ntp_flr_flat[start_idx:end_idx] if ntp_flr_flat is not None else None,
                rho_clip=rho_clip,
                rho_excess_scale=rho_excess_scale,
                rho_min_weight=rho_min_weight,
                rho_max_weight=rho_max_weight,
            )
            sums.append(s0)
            weights.append(w0)
        else:
            sums.append(zero)
            weights.append(zero)

        for idx in range(n_aux):
            denom = mtp_valids[idx]
            m_t = mtp_flats[idx][start_idx:end_idx]
            if denom > 0 and bool((m_t != IGNORE_INDEX).any().item()):
                lm = embedder.project_logits(h_s, proj_weight=mtp_heads[idx].weight).float()
                m_ref_s = mtp_ref_flats[idx][start_idx:end_idx] if mtp_ref_flats else None
                m_flr_s = mtp_flr_flats[idx][start_idx:end_idx] if mtp_flr_flats else None
                sm, wm = _weighted_ce_sum_and_weight(
                    lm,
                    m_t,
                    ref_nll=m_ref_s,
                    weight_floor=m_flr_s,
                    rho_clip=rho_clip,
                    rho_excess_scale=rho_excess_scale,
                    rho_min_weight=rho_min_weight,
                    rho_max_weight=rho_max_weight,
                )
                sums.append(sm)
                weights.append(wm)
            else:
                sums.append(zero)
                weights.append(zero)

        return torch.stack(sums), torch.stack(weights)

    n_heads_total = 1 + n_aux
    acc_sums = torch.zeros((n_heads_total,), device=hidden.device, dtype=torch.float32)
    acc_weights = torch.zeros((n_heads_total,), device=hidden.device, dtype=torch.float32)

    for start in range(0, total_tokens, chunk_tokens):
        end = min(total_tokens, start + chunk_tokens)
        ntp_s = ntp_flat[start:end]
        has_any = bool((ntp_s != IGNORE_INDEX).any().item()) or any(
            bool((mf[start:end] != IGNORE_INDEX).any().item()) for mf in mtp_flats
        )
        if not has_any:
            continue
        h_s = h_flat[start:end]
        if use_checkpoint and hidden.requires_grad:
            p_sums, p_weights = checkpoint(_slice_loss, h_s, start, end, use_reentrant=False)
        else:
            p_sums, p_weights = _slice_loss(h_s, start, end)
        acc_sums = acc_sums + p_sums
        acc_weights = acc_weights + p_weights.detach()

    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    if float(acc_weights[0].item()) > 0.0:
        total_loss = total_loss + acc_sums[0] / acc_weights[0].clamp(min=1e-6)
    if n_aux > 0:
        aux_scale = mtp_weight / float(n_aux)
        for idx in range(n_aux):
            if float(acc_weights[1 + idx].item()) > 0.0:
                total_loss = total_loss + aux_scale * (acc_sums[1 + idx] / acc_weights[1 + idx].clamp(min=1e-6))

    return total_loss, {
        "ntp_valid_tokens": float(ntp_valid),
        "vocab_ntp": float((acc_sums[0].detach() / acc_weights[0].clamp_min(1)).item()),
        "loss": float(total_loss.detach().item()),
    }
