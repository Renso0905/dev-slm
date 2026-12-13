"""Core micro-architecture layers hardened for native Windows RTX 3080 (torch 2.9+cu130)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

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
    """1D Rotary Position Embedding supporting KV-cache offsets."""

    def __init__(self, head_dim: int, max_seq_len: int = 1024, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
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
    """Apply rotary embedding to [B, H, T, Dh] tensor using [T, Dh/2] cos/sin."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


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
            # p_in.weight has shape [d_model, d_emb]; transpose gives [d_emb, d_model] for F.linear
            z = F.linear(hidden, self.p_in.weight.t().to(hidden.dtype))
        else:
            z = F.linear(hidden, proj_weight.to(hidden.dtype))
        logits = F.linear(z, self.emb.weight.to(z.dtype))
        return logits * self.logit_gain.to(logits.dtype)


class TransformerBlock(nn.Module):
    """Split-weight GQA + QK-Norm + RoPE + SwiGLU block with optional Entry-Only LoRA & V_0 residual."""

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
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_q_heads // n_kv_heads
        self.lora_rank = lora_rank
        self.lora_scale = 1.0

        self.n1 = FastRMSNorm(d_model)
        self.q_norm = FastRMSNorm(head_dim)
        self.k_norm = FastRMSNorm(head_dim)

        # Always keep Q, K, V and Gate, Up strictly split for clean Muon Newton-Schulz orthogonalization.
        self.wq = nn.Linear(d_model, n_q_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_q_heads * head_dim, d_model, bias=False)

        self.n2 = FastRMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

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

        self._init_weights()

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
        """Low-rank Entry-Only LoRA weights (optimized by AdamW, not Muon)."""
        if self.lora_rank <= 0:
            return []
        return [*self.lora_a.values(), *self.lora_b.values()]

    def adamw_no_decay_parameters(self) -> list[nn.Parameter]:
        return [self.n1.weight, self.q_norm.weight, self.k_norm.weight, self.n2.weight]

    def merge_entry_lora_for_inference(self) -> None:
        """Pre-merge W_entry = W_core + ΔW_entry into static buffers for zero inference LoRA cost."""
        if self.lora_rank <= 0:
            return
        with torch.no_grad():
            self._merged_entry_weights = {
                name: getattr(self, name).weight + self.lora_scale * (self.lora_b[name] @ self.lora_a[name])
                for name in self._LINEAR_NAMES
            }

    def unmerge_entry_lora(self) -> None:
        self._merged_entry_weights = None

    def _apply_linear(self, x: torch.Tensor, name: str, *, use_entry_lora: bool) -> torch.Tensor:
        base_w: torch.Tensor = getattr(self, name).weight
        if not use_entry_lora or self.lora_rank <= 0:
            return F.linear(x, base_w.to(x.dtype))
        if self._merged_entry_weights is not None and not self.training:
            return F.linear(x, self._merged_entry_weights[name].to(x.dtype))
        delta = self.lora_scale * (self.lora_b[name].to(x.dtype) @ self.lora_a[name].to(x.dtype))
        return F.linear(x, base_w.to(x.dtype) + delta)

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
        v_ep = self._apply_linear(h, "wv", use_entry_lora=use_entry_lora).view(
            u_count, ep_len, self.n_kv_heads, self.head_dim
        )
        return k_nope, v_ep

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
        use_cache: bool = False,
        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, q_len, _ = x.shape
        h = self.n1(x)

        q_nope = self.q_norm(
            self._apply_linear(h, "wq", use_entry_lora=use_entry_lora).view(bsz, q_len, self.n_q_heads, self.head_dim)
        ).transpose(1, 2)
        k_nope = self.k_norm(
            self._apply_linear(h, "wk", use_entry_lora=use_entry_lora).view(bsz, q_len, self.n_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_raw = self._apply_linear(h, "wv", use_entry_lora=use_entry_lora).view(
            bsz, q_len, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        v_local = v_raw
        if v0 is not None and v0_alpha is not None:
            alpha = v0_alpha.to(v_local.dtype).view(1, self.n_kv_heads, 1, 1)
            v_local = alpha * v_local + (1.0 - alpha) * v0.to(v_local.dtype)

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

        # Optional M2 Pre-RoPE Chunked [MEM] Cross-Attention with [NULL_MEM] zero-value slot.
        if mem_kv_bias is not None:
            k_mem_exp, v_mem_exp, mem_bias, chunk_size = mem_kv_bias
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
            attn_out = attn_out + o_mem

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_q_heads * self.head_dim)
        x = x + self._apply_linear(attn_out, "wo", use_entry_lora=use_entry_lora)

        h2 = self.n2(x)
        gate = F.silu(self._apply_linear(h2, "w_gate", use_entry_lora=use_entry_lora))
        up = self._apply_linear(h2, "w_up", use_entry_lora=use_entry_lora)
        x = x + self._apply_linear(gate * up, "w_down", use_entry_lora=use_entry_lora)

        return x, (v_raw if return_v0 else None), present_kv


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
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute fp32 NTP + auxiliary MTP k=4 CE in checkpointed token slices (prevents VRAM spikes).

    Uses reduction='sum' per slice normalized by exact valid token count so all-(-100) slices
    (e.g. Prefix-LM prefix chunks) never produce NaN and are skipped cleanly.
    """
    bsz, seq_len, d_model = hidden.shape
    h_flat = hidden.reshape(bsz * seq_len, d_model)
    ntp_flat = ntp_labels.reshape(bsz * seq_len)

    n_aux = len(mtp_heads) if (mtp_labels is not None and mtp_weight > 0.0) else 0
    mtp_flats = [mtp_labels[:, i, :].reshape(bsz * seq_len) for i in range(n_aux)] if n_aux > 0 else []

    ntp_valid = int((ntp_flat != IGNORE_INDEX).sum().item())
    mtp_valids = [int((mf != IGNORE_INDEX).sum().item()) for mf in mtp_flats]

    def _slice_loss(h_s: torch.Tensor, ntp_s: torch.Tensor, *mtp_s: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((), device=h_s.device, dtype=torch.float32)
        if ntp_valid > 0 and bool((ntp_s != IGNORE_INDEX).any().item()):
            logits0 = embedder.project_logits(h_s).float()
            out = out + F.cross_entropy(logits0, ntp_s, ignore_index=IGNORE_INDEX, reduction="sum") / ntp_valid
        for idx, m_t in enumerate(mtp_s):
            denom = mtp_valids[idx]
            if denom > 0 and bool((m_t != IGNORE_INDEX).any().item()):
                lm = embedder.project_logits(h_s, proj_weight=mtp_heads[idx].weight).float()
                out = out + (mtp_weight / max(1, n_aux)) * (
                    F.cross_entropy(lm, m_t, ignore_index=IGNORE_INDEX, reduction="sum") / denom
                )
        return out

    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    total_tokens = h_flat.shape[0]
    for start in range(0, total_tokens, chunk_tokens):
        end = min(total_tokens, start + chunk_tokens)
        h_s = h_flat[start:end]
        ntp_s = ntp_flat[start:end]
        m_s = tuple(mf[start:end] for mf in mtp_flats)
        has_any = bool((ntp_s != IGNORE_INDEX).any().item()) or any(bool((t != IGNORE_INDEX).any().item()) for t in m_s)
        if not has_any:
            continue
        if use_checkpoint and hidden.requires_grad:
            part = checkpoint(_slice_loss, h_s, ntp_s, *m_s, use_reentrant=False)
        else:
            part = _slice_loss(h_s, ntp_s, *m_s)
        total_loss = total_loss + part

    return total_loss, {
        "ntp_valid_tokens": float(ntp_valid),
        "loss": float(total_loss.detach().item()),
    }
