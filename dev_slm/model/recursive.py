"""M1/M2/M3 Recursive SLM (Prelude -> Looped Core x R -> Coda) with Entry/Gated LoRA, V_0, Lerp, JEPA & Memory."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dev_slm.config import READ_RANK, RecursiveSlmConfig
from dev_slm.memory.batcher import EpisodicMemoryBatch
from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.model.cooperation import ReadState
from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    allow_mask_to_additive,
    checkpointed_mtp_ce_loss,
    expand_kv_heads,
    sdpa_attention,
)
from dev_slm.model.pointer import PointerCoda, Sources


def _depth_attn_mix(
    stacked: torch.Tensor,
    depth_norm: FastRMSNorm,
    w_depth_q: torch.Tensor,
    *,
    mask_add: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute fp32 depth-wise softmax attention over [B, T, M, D] loop states."""
    keys = depth_norm(stacked)
    scores = torch.matmul(keys.float(), w_depth_q.float())
    if mask_add is not None:
        scores = scores + mask_add
    weights = F.softmax(scores, dim=-1).unsqueeze(-1)
    return (stacked.float() * weights).sum(dim=2).to(dtype=stacked.dtype)


@dataclass
class RecursiveKVCache:
    """Per-loop KV caches (+ optional Canon conv rolling states) for prompt prefill + decoding."""

    prelude_kv: tuple[torch.Tensor, torch.Tensor]
    core_kvs: list[tuple[torch.Tensor, torch.Tensor]]  # length == num_loops
    coda_kv: tuple[torch.Tensor, torch.Tensor]
    num_loops: int
    prelude_conv: tuple[torch.Tensor, ...] | None = None
    core_convs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    coda_conv: tuple[torch.Tensor, torch.Tensor] | None = None

    def expand_batch(self, batch_size: int) -> RecursiveKVCache:
        """Broadcast a BS=1 prompt cache across N_choices candidates without copying underlying storage."""

        def _exp(kv: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            return (kv[0].expand(batch_size, -1, -1, -1), kv[1].expand(batch_size, -1, -1, -1))

        def _exp_conv(conv: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
            return tuple(state.expand(batch_size, -1, -1) for state in conv)

        return RecursiveKVCache(
            prelude_kv=_exp(self.prelude_kv),
            core_kvs=[_exp(kv) for kv in self.core_kvs],
            coda_kv=_exp(self.coda_kv),
            num_loops=self.num_loops,
            prelude_conv=_exp_conv(self.prelude_conv) if self.prelude_conv is not None else None,
            core_convs=[_exp_conv(c) for c in self.core_convs] if self.core_convs is not None else None,
            coda_conv=_exp_conv(self.coda_conv) if self.coda_conv is not None else None,
        )


@dataclass
class EncodedEpisodicMemory:
    """Pre-encoded deduplicated episode states, live keys, and once-per-pass K/V with [NULL_MEM]."""

    k_ep_live: torch.Tensor  # [U, mem_key_dim] fp32 normalized
    k_mem_entry: torch.Tensor  # [B*n_chunks, H_q, K_mem + 1, Dh]
    v_mem_entry: torch.Tensor  # [B*n_chunks, H_q, K_mem + 1, Dh]
    k_mem_core: torch.Tensor  # [B*n_chunks, H_q, K_mem + 1, Dh]
    v_mem_core: torch.Tensor  # [B*n_chunks, H_q, K_mem + 1, Dh]
    chunk_tok_ep_idx: torch.Tensor  # [B*n_chunks, K_mem] int64
    chunk_tok_valid: torch.Tensor  # [B*n_chunks, K_mem] bool
    chunk_size: int
    n_chunks: int
    k_tok_live: torch.Tensor | None = None  # optional [B*n_chunks, K_mem, mem_key_dim] fp32 normalized
    sources: Sources | None = None

    def expand_batch(self, batch_size: int) -> EncodedEpisodicMemory:
        """Broadcast a BS=1 encoded eval memory buffer across N_choices candidates."""
        if self.n_chunks != 1:
            raise ValueError("expand_batch expects single-chunk eval memory (n_chunks == 1)")
        return EncodedEpisodicMemory(
            k_ep_live=self.k_ep_live,
            sources=self.sources.expand_batch(batch_size) if self.sources is not None else None,
            k_mem_entry=self.k_mem_entry.expand(batch_size, -1, -1, -1),
            v_mem_entry=self.v_mem_entry.expand(batch_size, -1, -1, -1),
            k_mem_core=self.k_mem_core.expand(batch_size, -1, -1, -1),
            v_mem_core=self.v_mem_core.expand(batch_size, -1, -1, -1),
            chunk_tok_ep_idx=self.chunk_tok_ep_idx.expand(batch_size, -1),
            chunk_tok_valid=self.chunk_tok_valid.expand(batch_size, -1),
            chunk_size=self.chunk_size,
            n_chunks=1,
            k_tok_live=(self.k_tok_live.expand(batch_size, -1, -1) if self.k_tok_live is not None else None),
        )


class WorkingMemoryRefiner(nn.Module):
    """M10-WM: shared-weight iterative refinement over temporary retrieved token states.

    Supports an exact parameter-matched no-exchange control (`exchange=False`), where
    self-attention is masked strictly to the diagonal so tokens update independently
    without cross-observation message passing. Zero-initialized output projection
    guarantees exact Stage-2 equivalence at step 0.
    """

    def __init__(
        self,
        d_model: int,
        *,
        wm_dim: int = 64,
        wm_heads: int = 4,
        wm_ff_dim: int = 96,
        rounds: int = 3,
        exchange: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.wm_dim = wm_dim
        self.wm_heads = wm_heads
        self.head_dim = wm_dim // wm_heads
        self.rounds = rounds
        self.exchange = exchange

        self.norm_in = FastRMSNorm(d_model)
        self.w_down = nn.Linear(d_model, wm_dim, bias=False)
        self.w_q_ctx = nn.Linear(d_model, wm_dim, bias=False)

        self.norm_attn = FastRMSNorm(wm_dim)
        self.wq = nn.Linear(wm_dim, wm_dim, bias=False)
        self.wk = nn.Linear(wm_dim, wm_dim, bias=False)
        self.wv = nn.Linear(wm_dim, wm_dim, bias=False)
        self.wo = nn.Linear(wm_dim, wm_dim, bias=False)

        self.norm_ff = FastRMSNorm(wm_dim)
        self.w_ff1 = nn.Linear(wm_dim, wm_ff_dim, bias=False)
        self.w_ff2 = nn.Linear(wm_ff_dim, wm_dim, bias=False)

        self.norm_out = FastRMSNorm(wm_dim)
        self.w_up = nn.Linear(wm_dim, d_model, bias=False)
        self.tok_key_gate = nn.Parameter(torch.tensor(-4.0))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.w_down.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        nn.init.normal_(self.w_q_ctx.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
        s = 1.0 / math.sqrt(self.wm_dim)
        for lin in (self.wq, self.wk, self.wv, self.wo, self.w_ff1):
            nn.init.normal_(lin.weight, mean=0.0, std=s)
        nn.init.normal_(self.w_ff2.weight, mean=0.0, std=1.0 / math.sqrt(self.w_ff2.in_features))
        nn.init.zeros_(self.w_up.weight)

    def decay_parameters(self) -> list[nn.Parameter]:
        return [
            self.w_down.weight,
            self.w_q_ctx.weight,
            self.wq.weight,
            self.wk.weight,
            self.wv.weight,
            self.wo.weight,
            self.w_ff1.weight,
            self.w_ff2.weight,
            self.w_up.weight,
        ]

    def no_decay_parameters(self) -> list[nn.Parameter]:
        return [
            self.norm_in.weight,
            self.norm_attn.weight,
            self.norm_ff.weight,
            self.norm_out.weight,
            self.tok_key_gate,
        ]

    def forward(
        self,
        x_chunk: torch.Tensor,
        tok_valid: torch.Tensor,
        query_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine [bn, K_mem, d_model] temporary memory token states for `self.rounds` shared passes."""
        bn, k_mem, _ = x_chunk.shape
        z = self.w_down(self.norm_in(x_chunk))
        q_bias = self.w_q_ctx(query_ctx).unsqueeze(1) if query_ctx is not None else None
        if q_bias is not None:
            z = z + q_bias

        eye = torch.eye(k_mem, device=x_chunk.device, dtype=torch.bool).unsqueeze(0)
        if self.exchange:
            allow = (tok_valid.unsqueeze(2) & tok_valid.unsqueeze(1)) | eye
        else:
            allow = eye.expand(bn, -1, -1)
        attn_mask = allow_mask_to_additive(allow, dtype=z.dtype)
        mask_f = tok_valid.unsqueeze(-1).to(z.dtype)

        for _ in range(self.rounds):
            h = self.norm_attn(z)
            q = self.wq(h).view(bn, k_mem, self.wm_heads, self.head_dim).transpose(1, 2)
            k = self.wk(h).view(bn, k_mem, self.wm_heads, self.head_dim).transpose(1, 2)
            v = self.wv(h).view(bn, k_mem, self.wm_heads, self.head_dim).transpose(1, 2)
            a = sdpa_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            a = a.transpose(1, 2).contiguous().view(bn, k_mem, self.wm_dim)
            z = z + self.wo(a)
            if q_bias is not None:
                z = z + 0.25 * q_bias
            ff = self.w_ff2(F.silu(self.w_ff1(self.norm_ff(z))))
            z = (z + ff) * mask_f

        delta = self.w_up(self.norm_out(z)) * mask_f
        return x_chunk + delta


class RecursiveSLM(nn.Module):
    """Locked M1/M2/M3 Prelude -> Looped Core x R -> Coda architecture (2M / 5M / 10M)."""

    def __init__(self, cfg: RecursiveSlmConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        self.embedder = TiedFactorizedEmbedding(cfg.vocab_size, cfg.d_emb, cfg.d_model)
        self.rope = RotaryEmbedding(
            cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            rope_fraction=cfg.rope_fraction,
        )

        self.prelude = TransformerBlock(
            full_canon=cfg.unified,
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=0,
            use_gated_attention=cfg.use_gated_attention,
            use_canon_layers=cfg.use_canon_layers,
            canon_kernel_size=cfg.canon_kernel_size,
        )
        self.core = TransformerBlock(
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
        self.coda = TransformerBlock(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=0,
            use_gated_attention=cfg.use_gated_attention,
            use_canon_layers=cfg.use_canon_layers,
            canon_kernel_size=cfg.canon_kernel_size,
        )

        self.pointer = PointerCoda(cfg.d_model) if cfg.unified else None
        self.loop_norm = FastRMSNorm(cfg.d_model) if cfg.unified else None
        if cfg.unified:
            self.loop_embedding = nn.Parameter(torch.zeros(cfg.r_train_max, cfg.d_model))
            self.exit_gate = nn.Parameter(torch.ones(cfg.r_train_max, cfg.d_model))

        # Bounded Value Residual gate for sensory KV heads only: alpha_h = sigmoid(g_alpha) in (0, 1).
        n_sensory_kv = cfg.n_kv_heads - cfg.relational_kv_heads
        self.g_alpha = nn.Parameter(torch.zeros(n_sensory_kv))
        # Loop-AttnRes (depth-wise softmax attention over [h_0] + recent_loop_states[-W:]) or static g_beta lerp.
        if cfg.use_loop_attn_res:
            self.g_beta: nn.Parameter | None = None
            shape = (cfg.r_train_max - 1, cfg.d_model) if cfg.unified else (cfg.d_model,)
            self.w_depth_q: nn.Parameter | None = nn.Parameter(torch.zeros(shape))
            self.depth_norm: FastRMSNorm | None = FastRMSNorm(cfg.d_model)
        else:
            self.g_beta = nn.Parameter(torch.full((cfg.d_model,), -0.4))
            self.w_depth_q = None
            self.depth_norm = None

        # Optional M2/M3 Token-ID Episodic Memory parameters (exact match to estimate_recursive_params).
        if cfg.use_episodic_memory:
            self.w_q_mem: nn.Linear | None = nn.Linear(cfg.d_model, cfg.mem_key_dim, bias=False)
            self.w_k_mem: nn.Linear | None = nn.Linear(cfg.d_model, cfg.mem_key_dim, bias=False)
            nn.init.normal_(self.w_q_mem.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))
            nn.init.normal_(self.w_k_mem.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))
            self.mem_seg_emb: nn.Parameter | None = nn.Parameter(torch.zeros(cfg.d_model))
            self.k_null: nn.Parameter | None = nn.Parameter(
                torch.randn(cfg.n_kv_heads, cfg.head_dim) * (1.0 / math.sqrt(cfg.head_dim))
            )
            self.g_tau: nn.Parameter | None = nn.Parameter(torch.tensor(-0.4))
            # Optional learnable [NULL_MEM] attention logit bias (init +2.0 -> silent by default until useful).
            self.null_mem_bias: nn.Parameter | None = (
                nn.Parameter(torch.tensor(2.0)) if cfg.use_null_mem_bias else None
            )
            self.wm_refiner: WorkingMemoryRefiner | None = (
                WorkingMemoryRefiner(
                    cfg.d_model,
                    wm_dim=cfg.wm_dim,
                    wm_heads=cfg.wm_heads,
                    wm_ff_dim=cfg.wm_ff_dim,
                    rounds=cfg.wm_rounds,
                    exchange=cfg.wm_exchange,
                )
                if cfg.wm_rounds > 0
                else None
            )
        else:
            self.w_q_mem = None
            self.w_k_mem = None
            self.mem_seg_emb = None
            self.k_null = None
            self.g_tau = None
            self.null_mem_bias = None
            self.wm_refiner = None

        self.final_norm = FastRMSNorm(cfg.d_model)
        self.mtp_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_emb, bias=False) for _ in range(cfg.mtp_aux_heads)]
        )
        for head in self.mtp_heads:
            nn.init.normal_(head.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))

        # Optional train-only <reg_0..2> Pre-Coda JEPA predictor (excluded from inference_parameters()).
        if cfg.use_reg_jepa:
            self.jepa_pred: nn.Linear | None = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            nn.init.normal_(self.jepa_pred.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))
        else:
            self.jepa_pred = None

    def inference_parameters(self) -> list[nn.Parameter]:
        """All parameters retained at inference (excludes train-only MTP heads and JEPA predictor)."""
        train_only_ids = {id(p) for p in self.mtp_heads.parameters()}
        if self.jepa_pred is not None:
            train_only_ids.update(id(p) for p in self.jepa_pred.parameters())
        return [p for p in self.parameters() if id(p) not in train_only_ids]

    def parameter_groups_for_optim(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Return (muon_params, adamw_decay_params, adamw_no_decay_params)."""
        muon: list[nn.Parameter] = [
            *self.prelude.muon_parameters(),
            *self.core.muon_parameters(),
            *self.coda.muon_parameters(),
        ]
        adamw_decay: list[nn.Parameter] = [
            self.embedder.p_in.weight,
            *self.prelude.adamw_decay_parameters(),
            *self.core.adamw_decay_parameters(),
            *self.coda.adamw_decay_parameters(),
            *[h.weight for h in self.mtp_heads],
        ]
        if self.jepa_pred is not None:
            adamw_decay.append(self.jepa_pred.weight)

        adamw_no_decay: list[nn.Parameter] = [
            self.embedder.emb.weight,
            self.embedder.emb_norm.weight,
            self.embedder.logit_gain,
            *self.prelude.adamw_no_decay_parameters(),
            *self.core.adamw_no_decay_parameters(),
            *self.coda.adamw_no_decay_parameters(),
            self.g_alpha,
            self.final_norm.weight,
        ]
        if self.pointer is not None:
            for p in self.pointer.parameters():
                (adamw_decay if p.ndim == 2 else adamw_no_decay).append(p)
        if self.loop_norm is not None:
            adamw_no_decay.extend([self.loop_norm.weight, self.loop_embedding, self.exit_gate])
        if self.g_beta is not None:
            adamw_no_decay.append(self.g_beta)
        if self.w_depth_q is not None and self.depth_norm is not None:
            adamw_no_decay.extend([self.w_depth_q, self.depth_norm.weight])
        if self.cfg.use_episodic_memory:
            assert self.w_q_mem is not None and self.w_k_mem is not None
            assert self.mem_seg_emb is not None and self.k_null is not None and self.g_tau is not None
            adamw_decay.extend([self.w_q_mem.weight, self.w_k_mem.weight])
            adamw_no_decay.extend([self.mem_seg_emb, self.k_null, self.g_tau])
            if self.null_mem_bias is not None:
                adamw_no_decay.append(self.null_mem_bias)
            if self.wm_refiner is not None:
                adamw_decay.extend(self.wm_refiner.decay_parameters())
                adamw_no_decay.extend(self.wm_refiner.no_decay_parameters())
        return muon, adamw_decay, adamw_no_decay

    def contractive_beta(self, dtype: torch.dtype) -> torch.Tensor:
        assert self.g_beta is not None, "contractive_beta is disabled when use_loop_attn_res=True"
        return (0.25 * torch.sigmoid(self.g_beta)).to(dtype=dtype)

    def value_residual_alpha(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.sigmoid(self.g_alpha).to(dtype=dtype)

    def mem_temperature(self) -> torch.Tensor:
        assert self.g_tau is not None
        return 10.0 * torch.sigmoid(self.g_tau.float())

    def clamp_null_mem_bias(self, min_val: float = -2.5, max_val: float = 1.5) -> None:
        """Clamp learnable [NULL_MEM] attention logit bias to prevent gate starvation."""
        if self.null_mem_bias is not None:
            with torch.no_grad():
                self.null_mem_bias.clamp_(min=min_val, max=max_val)

    def encode_episodic_memory(
        self,
        mem_batch: EpisodicMemoryBatch,
        *,
        ep_chunk_size: int = 256,
        query_ctx: torch.Tensor | None = None,
        fact_ids: torch.Tensor | None = None,
        causal_source: bool = False,
    ) -> EncodedEpisodicMemory:
        """Re-encode unique episodes ONCE via chunked/checkpointed bidir Prelude and precompute K/V + [NULL_MEM]."""
        if not self.cfg.use_episodic_memory:
            raise RuntimeError("encode_episodic_memory called on an M1 model with use_episodic_memory=False.")
        if fact_ids is not None:
            if self.wm_refiner is not None and not self.cfg.unified:
                raise ValueError("Fact keys and the working-memory refiner both override token keys")
            if fact_ids.shape != mem_batch.chunk_tok_valid.shape or fact_ids.dtype != torch.long:
                raise ValueError("Expected integer fact IDs aligned to packed memory tokens")
        assert self.w_k_mem is not None and self.mem_seg_emb is not None and self.k_null is not None

        u_ids = mem_batch.unique_ep_ids  # [U, L_ep]
        u_mask = mem_batch.unique_ep_mask  # [U, L_ep]
        u_count, ep_len = u_ids.shape

        # Intra-episode bidirectional Prelude pass.
        # During training, slice U into chunks of <= ep_chunk_size under activation checkpointing
        # so large U never triggers WDDM VRAM spikes on a 10 GB RTX 3080.
        eye = torch.eye(ep_len, device=u_ids.device, dtype=torch.bool).unsqueeze(0)

        def _encode_ep_slice(ids_s: torch.Tensor, mask_s: torch.Tensor) -> torch.Tensor:
            x0_s = self.embedder.embed(ids_s)
            bidir_allow_s = (mask_s.unsqueeze(2) & mask_s.unsqueeze(1)) | eye
            if causal_source:
                bidir_allow_s = bidir_allow_s.tril()
            bidir_add_s = allow_mask_to_additive(bidir_allow_s, dtype=x0_s.dtype)
            x_ep_s, _, _ = self.prelude(
                x0_s,
                self.rope,
                attn_mask=bidir_add_s,
                is_causal=False,
                token_mask=mask_s,
            )
            return x_ep_s * mask_s.unsqueeze(-1).to(x_ep_s.dtype)

        if self.training and u_count > ep_chunk_size:
            parts: list[torch.Tensor] = []
            for start in range(0, u_count, ep_chunk_size):
                end = min(u_count, start + ep_chunk_size)
                ids_s = u_ids[start:end]
                mask_s = u_mask[start:end]
                parts.append(checkpoint(_encode_ep_slice, ids_s, mask_s, use_reentrant=False))
            x_ep = torch.cat(parts, dim=0)
        elif self.training and u_count > 0:
            x_ep = checkpoint(_encode_ep_slice, u_ids, u_mask, use_reentrant=False)
        else:
            x_ep = _encode_ep_slice(u_ids, u_mask)

        # Live normalized episode keys in fp32 for stable cosine similarity gradients.
        mask_f = u_mask.unsqueeze(-1).float()
        ep_mean = (x_ep.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        k_ep_live = F.normalize(F.linear(ep_mean, self.w_k_mem.weight.float()), dim=-1)

        # Tag with [MEM] segment embedding.
        x_ep_tagged = x_ep + self.mem_seg_emb.to(x_ep.dtype).view(1, 1, -1)

        bsz, n_chunks, k_mem = mem_batch.chunk_tok_flat_idx.shape
        bn = bsz * n_chunks
        flat_idx = mem_batch.chunk_tok_flat_idx.reshape(bn * k_mem)
        n_kv, dh = self.cfg.n_kv_heads, self.cfg.head_dim
        n_rep = self.cfg.n_q_heads // n_kv
        chunk_ep_idx = mem_batch.chunk_tok_ep_idx.reshape(bn, k_mem)
        chunk_valid = mem_batch.chunk_tok_valid.reshape(bn, k_mem)

        k_null_norm = self.core.k_norm(self.k_null).to(x_ep.dtype).view(1, n_kv, 1, dh).expand(bn, -1, -1, -1)
        v_null_zero = torch.zeros((bn, n_kv, 1, dh), device=x_ep.device, dtype=x_ep.dtype)
        k_tok_live: torch.Tensor | None = None

        if self.cfg.unified and fact_ids is None and mem_batch.origins is not None:
            fact_ids = mem_batch.origins[..., 1]
        if fact_ids is not None:
            # Pool the *same* jointly contextualized states by original observation.
            # IDs are local to a chunk. Never pool across packed episodes or padding.
            ids = fact_ids.reshape(bn, k_mem)
            same = ids[:, :, None] == ids[:, None, :]
            same &= chunk_ep_idx[:, :, None] == chunk_ep_idx[:, None, :]
            same &= chunk_valid[:, :, None] & chunk_valid[:, None, :]
            packed = x_ep.flatten(0, 1).index_select(0, flat_idx).view(bn, k_mem, -1)
            with torch.autocast(x_ep.device.type, enabled=False):
                means = torch.bmm(F.normalize(same.float(), p=1, dim=-1), packed.float())
            k_tok_live = F.normalize(F.linear(means, self.w_k_mem.weight.float()), dim=-1)
            # Reuse the exact original key for complete single-fact episodes.
            # Even a rounding difference here can flip a close bf16 decision.
            whole = chunk_valid & (same.sum(-1) == u_mask.sum(-1)[chunk_ep_idx])
            k_tok_live = torch.where(whole.unsqueeze(-1), k_ep_live[chunk_ep_idx], k_tok_live)

        if self.wm_refiner is not None:
            # Gather temporary chunk working-memory buffer [bn, K_mem, d_model] and refine iteratively.
            x_chunk = x_ep_tagged.reshape(u_count * ep_len, self.cfg.d_model).index_select(0, flat_idx)
            x_chunk = x_chunk.view(bn, k_mem, self.cfg.d_model)
            q_ctx_bn = query_ctx
            if q_ctx_bn is not None and q_ctx_bn.shape[0] != bn:
                if q_ctx_bn.shape[0] == bsz and n_chunks > 1:
                    q_ctx_bn = q_ctx_bn.unsqueeze(1).expand(bsz, n_chunks, -1).reshape(bn, -1)
                else:
                    q_ctx_bn = None
            m_refined = self.wm_refiner(x_chunk, chunk_valid, query_ctx=q_ctx_bn)

            k_g_entry, v_g_entry = self.core.project_mem_kv(m_refined, use_entry_lora=True)
            k_g_core, v_g_core = self.core.project_mem_kv(m_refined, use_entry_lora=False)
            k_entry_all = torch.cat([k_g_entry.transpose(1, 2), k_null_norm.to(k_g_entry.dtype)], dim=2)
            v_entry_all = torch.cat([v_g_entry.transpose(1, 2), v_null_zero.to(v_g_entry.dtype)], dim=2)
            k_core_all = torch.cat([k_g_core.transpose(1, 2), k_null_norm.to(k_g_core.dtype)], dim=2)
            v_core_all = torch.cat([v_g_core.transpose(1, 2), v_null_zero.to(v_g_core.dtype)], dim=2)
            k_entry_exp, v_entry_exp = expand_kv_heads(k_entry_all, n_rep), expand_kv_heads(v_entry_all, n_rep)
            k_core_exp, v_core_exp = expand_kv_heads(k_core_all, n_rep), expand_kv_heads(v_core_all, n_rep)

            # Per-token refined live key smoothly blended with episode-mean key.
            d_key = k_ep_live.shape[-1]
            k_ep_exp = k_ep_live.index_select(0, chunk_ep_idx.reshape(-1)).view(bn, k_mem, d_key)
            if k_tok_live is not None:
                k_ep_exp = k_tok_live
            k_tok_raw = F.normalize(F.linear(m_refined.float(), self.w_k_mem.weight.float()), dim=-1)
            g = torch.sigmoid(self.wm_refiner.tok_key_gate.float())
            k_tok_live = F.normalize((1.0 - g) * k_ep_exp + g * k_tok_raw, dim=-1)
        else:
            k_u_entry, v_u_entry = self.core.project_mem_kv(x_ep_tagged, use_entry_lora=True)
            k_u_core, v_u_core = self.core.project_mem_kv(x_ep_tagged, use_entry_lora=False)

            def _gather_with_null(k_u: torch.Tensor, v_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                k_g = k_u.reshape(u_count * ep_len, n_kv, dh).index_select(0, flat_idx)
                v_g = v_u.reshape(u_count * ep_len, n_kv, dh).index_select(0, flat_idx)
                k_g = k_g.view(bn, k_mem, n_kv, dh).transpose(1, 2)  # [bn, H_kv, K_mem, Dh]
                v_g = v_g.view(bn, k_mem, n_kv, dh).transpose(1, 2)
                k_all = torch.cat([k_g, k_null_norm.to(k_g.dtype)], dim=2)
                v_all = torch.cat([v_g, v_null_zero.to(v_g.dtype)], dim=2)
                return expand_kv_heads(k_all, n_rep), expand_kv_heads(v_all, n_rep)

            k_entry_exp, v_entry_exp = _gather_with_null(k_u_entry, v_u_entry)
            k_core_exp, v_core_exp = _gather_with_null(k_u_core, v_u_core)

        return EncodedEpisodicMemory(
            k_ep_live=k_ep_live,
            sources=self.pointer.encode(mem_batch, x_ep) if self.pointer is not None else None,
            k_mem_entry=k_entry_exp,
            v_mem_entry=v_entry_exp,
            k_mem_core=k_core_exp,
            v_mem_core=v_core_exp,
            chunk_tok_ep_idx=chunk_ep_idx,
            chunk_tok_valid=chunk_valid,
            chunk_size=mem_batch.chunk_size,
            n_chunks=n_chunks,
            k_tok_live=k_tok_live,
        )

    @torch.no_grad()
    def encode_query_vector(
        self,
        input_ids: torch.Tensor,
        *,
        attention_allow_mask: torch.Tensor | None = None,
        tail_tokens: int = 16,
    ) -> torch.Tensor:
        """Compute L2-normalized [B, mem_key_dim] fp32 dense retrieval query from Prelude states."""
        if not self.cfg.use_episodic_memory or self.w_q_mem is None:
            raise RuntimeError("encode_query_vector requires use_episodic_memory=True.")
        x_pre = self.forward_prelude_hidden(input_ids, attention_allow_mask=attention_allow_mask)
        take = min(x_pre.shape[1], max(1, tail_tokens))
        pooled = x_pre[:, -take:, :].float().mean(dim=1)
        return F.normalize(F.linear(pooled, self.w_q_mem.weight.float()), dim=-1)

    def compute_mem_infonce_loss(
        self,
        q_states: torch.Tensor,
        k_ep_live: torch.Tensor,
        target_pos_ep_idx: torch.Tensor,
        *,
        temperature: float = 0.1,
        uniformity_weight: float = 0.05,
    ) -> torch.Tensor:
        """Contrastive InfoNCE + hypersphere uniformity regularizer preventing dense-key cone collapse."""
        assert self.w_q_mem is not None
        valid = target_pos_ep_idx >= 0
        if not bool(valid.any().item()):
            return torch.zeros((), device=q_states.device, dtype=torch.float32)
        q_norm = F.normalize(F.linear(q_states[valid].float(), self.w_q_mem.weight.float()), dim=-1)
        k_f = k_ep_live.float()
        logits = (q_norm @ k_f.t()) / max(temperature, 1e-3)
        loss = F.cross_entropy(logits, target_pos_ep_idx[valid])
        if uniformity_weight > 0.0 and k_f.shape[0] >= 2:
            sim_mat = k_f @ k_f.t()
            off_diag = ~torch.eye(k_f.shape[0], device=k_f.device, dtype=torch.bool)
            loss = loss + uniformity_weight * sim_mat[off_diag].pow(2).mean()
        return loss

    def _compute_mem_bias_static(
        self, h_in: torch.Tensor, k_tok: torch.Tensor, tok_valid: torch.Tensor
    ) -> torch.Tensor:
        """Single-chunk causal score(q_live, k_tok) bias with learnable/0.0 [NULL_MEM] (CUDA-graph safe)."""
        assert self.w_q_mem is not None
        bsz, q_len, _ = h_in.shape
        q_live = F.normalize(F.linear(h_in.float(), self.w_q_mem.weight.float()), dim=-1)  # [B, Q, D_key]
        k_exp = k_tok.expand(bsz, -1, -1) if k_tok.shape[0] == 1 and bsz > 1 else k_tok
        cos_sim = torch.bmm(q_live, k_exp.transpose(1, 2))  # [B, Q, K_mem]
        tau = self.mem_temperature()
        bias_mem = cos_sim * tau
        invalid = ~tok_valid.unsqueeze(1)  # [1 or B, 1, K_mem]
        bias_mem = bias_mem.masked_fill(invalid, float("-inf"))
        null_col = torch.zeros((bsz, q_len, 1), device=h_in.device, dtype=bias_mem.dtype)
        if self.null_mem_bias is not None:
            null_col = null_col + self.null_mem_bias.float()
        return torch.cat([bias_mem, null_col], dim=-1).unsqueeze(1).to(h_in.dtype)

    def _compute_mem_bias(self, h_in: torch.Tensor, enc_mem: EncodedEpisodicMemory) -> torch.Tensor:
        """Compute per-token causal score(q_live, k_ep_live) bias with learnable/0.0 [NULL_MEM] slot."""
        assert self.w_q_mem is not None
        bsz, q_len, _ = h_in.shape
        n_chunks = enc_mem.n_chunks
        c_size = enc_mem.chunk_size

        q_live = F.normalize(F.linear(h_in.float(), self.w_q_mem.weight.float()), dim=-1)  # [B, Q, D_key]
        if n_chunks == 1:
            q_chunked = q_live  # [B, Q, D_key]
            c_eff = q_len
        else:
            padded = n_chunks * c_size
            if q_len < padded:
                q_live = F.pad(q_live, (0, 0, 0, padded - q_len))
            q_chunked = q_live.view(bsz * n_chunks, c_size, -1)
            c_eff = c_size

        bn, k_mem = enc_mem.chunk_tok_ep_idx.shape
        if enc_mem.k_tok_live is not None:
            k_tok = enc_mem.k_tok_live
        else:
            d_key = enc_mem.k_ep_live.shape[-1]
            k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(bn, k_mem, d_key)
        cos_sim = torch.bmm(q_chunked, k_tok.transpose(1, 2))  # [bn, c_eff, K_mem]
        tau = self.mem_temperature()
        bias_mem = cos_sim * tau
        invalid = ~enc_mem.chunk_tok_valid.unsqueeze(1)  # [bn, 1, K_mem]
        bias_mem = bias_mem.masked_fill(invalid, float("-inf"))
        null_col = torch.zeros((bn, c_eff, 1), device=h_in.device, dtype=bias_mem.dtype)
        if self.null_mem_bias is not None:
            null_col = null_col + self.null_mem_bias.float()
        return torch.cat([bias_mem, null_col], dim=-1).unsqueeze(1).to(h_in.dtype)

    @torch.no_grad()
    def refresh_store_dense_keys(
        self, store: TokenIdEpisodicStore, *, device: torch.device | str, pad_id: int = 2, batch_size: int = 256
    ) -> int:
        """Refresh cached k_ep_index vectors in a TokenIdEpisodicStore via bidirectional Prelude."""
        if not self.cfg.use_episodic_memory or self.w_k_mem is None:
            return 0
        was_training = self.training
        self.eval()
        dev = torch.device(device)
        eids = store.all_episode_ids()
        for start in range(0, len(eids), batch_size):
            batch_ids = eids[start : start + batch_size]
            seqs = [store.get(eid).token_ids for eid in batch_ids]
            max_len = max(len(s) for s in seqs)
            tok_t = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
            mask_t = torch.zeros((len(seqs), max_len), dtype=torch.bool, device=dev)
            for row, s in enumerate(seqs):
                tok_t[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask_t[row, : len(s)] = True
            eye = torch.eye(max_len, device=dev, dtype=torch.bool).unsqueeze(0)
            bidir_allow = (mask_t.unsqueeze(2) & mask_t.unsqueeze(1)) | eye
            x0 = self.embedder.embed(tok_t)
            x_ep, _, _ = self.prelude(
                x0,
                self.rope,
                attn_mask=allow_mask_to_additive(bidir_allow, dtype=x0.dtype),
                is_causal=False,
                token_mask=mask_t,
            )
            x_ep = x_ep * mask_t.unsqueeze(-1).to(x_ep.dtype)
            mf = mask_t.unsqueeze(-1).float()
            ep_mean = (x_ep.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            keys = F.normalize(F.linear(ep_mean, self.w_k_mem.weight.float()), dim=-1).cpu().numpy()
            for eid, vec in zip(batch_ids, keys, strict=True):
                store.set_dense_key(eid, vec)
        if was_training:
            self.train()
        return len(eids)

    def forward_prelude_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        attention_allow_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Embedder -> Prelude only (ideal semantic representation space for sorting/clustering)."""
        x0 = self.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x0.dtype) if attention_allow_mask is not None else None
        )
        x_pre, _, _ = self.prelude(
            x0,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            return_v0=False,
            use_cache=False,
        )
        return x_pre

    def _compute_loop_input(
        self,
        x_pre: torch.Tensor,
        recent_states: Sequence[torch.Tensor],
        loop_idx: int = 1,
    ) -> torch.Tensor:
        """Compute Core Loop r input from [h_0] + recent_loop_states[-W:] (Loop-AttnRes) or g_beta lerp."""
        if not recent_states:
            return x_pre
        if self.cfg.use_loop_attn_res:
            assert self.w_depth_q is not None and self.depth_norm is not None
            sources = [x_pre, *recent_states[-self.cfg.loop_attn_res_window :]]
            stacked = torch.stack(sources, dim=2)  # [B, T, M, D]
            query = self.w_depth_q
            if self.cfg.unified:
                query = query[min(loop_idx, self.cfg.r_train_max - 1) - 1]
                # Each channel group can choose a different mixture of the same recent states.
                shape = (self.cfg.n_q_heads, self.cfg.head_dim)
                keys = self.depth_norm(stacked).float().unflatten(-1, shape)
                scores = (keys * query.float().view(shape)).sum(-1)
                values = stacked.float().unflatten(-1, shape)
                mixed = (values * scores.softmax(dim=2).unsqueeze(-1)).sum(dim=2)
                return mixed.flatten(-2).to(stacked.dtype)
            return _depth_attn_mix(stacked, self.depth_norm, query)
        h_cur = recent_states[-1]
        beta = self.contractive_beta(h_cur.dtype).view(1, 1, -1)
        return (1.0 - beta) * h_cur + beta * x_pre

    def _core_loop_step_cached(
        self,
        h: torch.Tensor,
        x_pre: torch.Tensor,
        v0: torch.Tensor,
        add_mask: torch.Tensor | None,
        *,
        loop_idx: int,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_conv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        enc_mem: EncodedEpisodicMemory | None = None,
        recent_states: Sequence[torch.Tensor] | None = None,
        read_state: ReadState | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        slot = min(loop_idx, self.cfg.r_train_max - 1)
        if self.loop_norm is not None:
            x_pre = self.loop_norm(x_pre)
        if loop_idx == 0:
            h_in = x_pre
        else:
            history = recent_states if recent_states is not None else (h,)
            h_in = self._compute_loop_input(x_pre, history, loop_idx)
        if self.cfg.unified:
            h_in = h_in + self.loop_embedding[slot].to(h_in.dtype)

        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        if enc_mem is not None:
            k_m = enc_mem.k_mem_entry if loop_idx == 0 else enc_mem.k_mem_core
            v_m = enc_mem.v_mem_entry if loop_idx == 0 else enc_mem.v_mem_core
            bias = self._compute_mem_bias(h_in, enc_mem)
            mem_kv_bias = (k_m, v_m, bias, enc_mem.chunk_size)

        alpha = self.value_residual_alpha(h_in.dtype)
        h_out, _, present_kv, present_conv = self.core.forward_cached(
            h_in,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            use_entry_lora=(loop_idx == 0),
            v0=v0,
            v0_alpha=alpha,
            past_kv=past_kv,
            past_conv=past_conv,
            use_cache=use_cache,
            mem_kv_bias=mem_kv_bias,
            read_state=read_state,
        )
        if self.cfg.unified:
            h_out = torch.lerp(h_in, h_out, self.exit_gate[slot].to(h_in.dtype))
        return h_out, present_kv, present_conv

    def _core_loop_step(
        self,
        h: torch.Tensor,
        x_pre: torch.Tensor,
        v0: torch.Tensor,
        add_mask: torch.Tensor | None,
        *,
        loop_idx: int,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        enc_mem: EncodedEpisodicMemory | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h_out, present_kv, _ = self._core_loop_step_cached(
            h,
            x_pre,
            v0,
            add_mask,
            loop_idx=loop_idx,
            past_kv=past_kv,
            use_cache=use_cache,
            enc_mem=enc_mem,
        )
        return h_out, present_kv

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        attention_allow_mask: torch.Tensor | None = None,
        past_cache: RecursiveKVCache | None = None,
        use_cache: bool = False,
        adaptive_eps: float | None = None,
        r_min: int | None = None,
        active_pos: int = -1,
        checkpoint_loops: bool = False,
        mem_batch: EpisodicMemoryBatch | None = None,
        encoded_mem: EncodedEpisodicMemory | None = None,
        mem_query_len: int | None = None,
        depth_trace: list[dict[str, float]] | None = None,
    ) -> tuple[torch.Tensor, RecursiveKVCache | None, int]:
        """Run Prelude -> Core x R (optionally with chunked [MEM]) -> Coda -> Final RMSNorm."""
        default_loops = past_cache.num_loops if past_cache is not None else self.cfg.r_train_max
        r_max = num_loops if num_loops is not None else default_loops
        if past_cache is not None and r_max > past_cache.num_loops:
            raise ValueError(f"Requested num_loops={r_max} exceeds cached prompt depth {past_cache.num_loops}")

        x0 = self.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x0.dtype) if attention_allow_mask is not None else None
        )

        x_pre, v0, pre_kv, pre_conv = self.prelude.forward_cached(
            x0,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            return_v0=True,
            past_kv=past_cache.prelude_kv if past_cache is not None else None,
            past_conv=past_cache.prelude_conv if past_cache is not None else None,
            use_cache=use_cache,
        )
        assert v0 is not None

        def record_change(before, after):
            before, after = before.detach().float(), after.detach().float()
            change = 1 - F.cosine_similarity(before, after, dim=-1)
            relative = (after - before).norm(dim=-1) / before.norm(dim=-1).clamp_min(1e-8)
            depth_trace.append({"cosine_change": change.mean().item(), "relative_change": relative.mean().item()})

        if depth_trace is not None:
            record_change(x0, x_pre)
        enc_mem = encoded_mem
        if enc_mem is None and mem_batch is not None and self.cfg.use_episodic_memory:
            q_ctx = None
            if self.wm_refiner is not None and mem_query_len is not None and mem_query_len > 0:
                q_ctx = x_pre[:, :mem_query_len, :].mean(dim=1)
            enc_mem = self.encode_episodic_memory(mem_batch, query_ctx=q_ctx)

        h = x_pre
        recent_states: list[torch.Tensor] = []
        read_state = ReadState()
        max_hist = self.cfg.loop_attn_res_window if self.cfg.use_loop_attn_res else 1
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        core_convs: list[tuple[torch.Tensor, torch.Tensor]] = []
        min_loops = r_min if r_min is not None else self.cfg.r_eval_min
        loops_run = 0

        for r in range(r_max):
            if depth_trace is not None:
                before = h
            prev_active = h[:, active_pos, :] if adaptive_eps is not None else None
            past_core_kv = past_cache.core_kvs[r] if past_cache is not None else None
            past_core_conv = (
                past_cache.core_convs[r]
                if (past_cache is not None and past_cache.core_convs is not None)
                else None
            )

            if checkpoint_loops and self.training and not use_cache and r_max > 2:
                w_states = recent_states[-max_hist:]

                def _fn(xp, v_init, previous_read, *states, r_i=r):
                    # Recompute from this pass's input during backward, never the final state.
                    local = ReadState(previous_read)
                    out_h, _, _ = self._core_loop_step_cached(
                        states[-1] if states else xp,
                        xp,
                        v_init,
                        add_mask,
                        loop_idx=r_i,
                        enc_mem=enc_mem,
                        recent_states=states,
                        read_state=local,
                    )
                    return out_h, local.value

                h, read_state.value = checkpoint(_fn, x_pre, v0, read_state.value, *w_states, use_reentrant=False)
                present_core_kv, present_core_conv = None, None
            else:
                h, present_core_kv, present_core_conv = self._core_loop_step_cached(
                    h,
                    x_pre,
                    v0,
                    add_mask,
                    loop_idx=r,
                    past_kv=past_core_kv,
                    past_conv=past_core_conv,
                    use_cache=use_cache,
                    enc_mem=enc_mem,
                    recent_states=recent_states,
                    read_state=read_state,
                )

            if depth_trace is not None:
                record_change(before, h)
            recent_states.append(h)
            if len(recent_states) > max_hist:
                recent_states = recent_states[-max_hist:]
            if use_cache and present_core_kv is not None:
                core_kvs.append(present_core_kv)
                if present_core_conv is not None:
                    core_convs.append(present_core_conv)
            loops_run = r + 1

            # Scale-invariant cosine convergence early exit strictly on active position(s).
            if adaptive_eps is not None and not self.training and loops_run >= min_loops and prev_active is not None:
                cur_active = h[:, active_pos, :]
                cos_sim = F.cosine_similarity(cur_active.float(), prev_active.float(), dim=-1)
                if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                    break

        out, _, coda_kv, coda_conv = self.coda.forward_cached(
            h,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            past_kv=past_cache.coda_kv if past_cache is not None else None,
            past_conv=past_cache.coda_conv if past_cache is not None else None,
            use_cache=use_cache,
        )
        next_cache = (
            RecursiveKVCache(
                prelude_kv=pre_kv,
                core_kvs=core_kvs,
                coda_kv=coda_kv,
                num_loops=loops_run,
                prelude_conv=pre_conv,
                core_convs=(core_convs if core_convs else None),
                coda_conv=coda_conv,
            )
            if (use_cache and pre_kv is not None and coda_kv is not None)
            else None
        )
        return self.final_norm(out), next_cache, loops_run

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        attention_allow_mask: torch.Tensor | None = None,
        past_cache: RecursiveKVCache | None = None,
        use_cache: bool = False,
        adaptive_eps: float | None = None,
        r_min: int | None = None,
        active_pos: int = -1,
        mem_batch: EpisodicMemoryBatch | None = None,
        encoded_mem: EncodedEpisodicMemory | None = None,
    ) -> tuple[torch.Tensor, RecursiveKVCache | None, int]:
        hidden, next_cache, loops_run = self.forward_hidden(
            input_ids,
            num_loops=num_loops,
            attention_allow_mask=attention_allow_mask,
            past_cache=past_cache,
            use_cache=use_cache,
            adaptive_eps=adaptive_eps,
            r_min=r_min,
            active_pos=active_pos,
            checkpoint_loops=False,
            mem_batch=mem_batch,
            encoded_mem=encoded_mem,
        )
        return self.embedder.project_logits(hidden), next_cache, loops_run

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        ntp_labels: torch.Tensor,
        mtp_labels: torch.Tensor | None = None,
        *,
        num_loops: int = 8,
        attention_allow_mask: torch.Tensor | None = None,
        mtp_weight: float = 0.2,
        chunk_tokens: int = 4096,
        checkpoint_loops: bool = True,
        mem_batch: EpisodicMemoryBatch | None = None,
        deep_supervision: bool = False,
        deep_sup_weight: float = 0.30,
        jepa_weight: float = 0.0,
        prefix_len: int | None = None,
        fixed_point_weight: float = 0.0,
        infonce_weight: float = 0.0,
        ntp_ref_nll: torch.Tensor | None = None,
        mtp_ref_nll: torch.Tensor | None = None,
        ntp_weight_floor: torch.Tensor | None = None,
        mtp_weight_floor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute NTP + MTP k=4 CE with optional DeepSup, Pre-Coda <reg> JEPA, InfoNCE, & Self-RHO-1."""
        r_max = num_loops
        enc_mem: EncodedEpisodicMemory | None = None
        x0 = self.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x0.dtype) if attention_allow_mask is not None else None
        )

        x_pre, v0, _ = self.prelude(
            x0,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            return_v0=True,
            use_cache=False,
        )
        assert v0 is not None
        if mem_batch is not None and self.cfg.use_episodic_memory:
            query = None
            if self.cfg.unified and prefix_len:
                query = x_pre[:, :prefix_len].mean(1)
            enc_mem = self.encode_episodic_memory(mem_batch, query_ctx=query)

        h = x_pre
        recent_states: list[torch.Tensor] = []
        read_state = ReadState()
        max_hist = self.cfg.loop_attn_res_window if self.cfg.use_loop_attn_res else 1
        use_ckpt = checkpoint_loops and self.training and r_max > 2
        # Midpoint loop index (0-based): always >= 1 (i.e. >= Loop 2) so Loop 1 LoRA_entry stays specialized.
        mid_loop_idx = (max(2, min(r_max - 1, r_max // 2)) - 1) if (deep_supervision and r_max >= 4) else -1
        h_mid: torch.Tensor | None = None
        h_prev_last: torch.Tensor | None = None

        for r in range(r_max):
            if fixed_point_weight > 0.0 and r_max >= 6 and r == r_max - 1:
                h_prev_last = h

            if use_ckpt:
                w_states = recent_states[-max_hist:]

                def _fn(xp, v_init, previous_read, *states, r_i=r):
                    # Recompute from this pass's input during backward, never the final state.
                    local = ReadState(previous_read)
                    out_h, _, _ = self._core_loop_step_cached(
                        states[-1] if states else xp,
                        xp,
                        v_init,
                        add_mask,
                        loop_idx=r_i,
                        enc_mem=enc_mem,
                        recent_states=states,
                        read_state=local,
                    )
                    return out_h, local.value

                h, read_state.value = checkpoint(_fn, x_pre, v0, read_state.value, *w_states, use_reentrant=False)
            else:
                h, _, _ = self._core_loop_step_cached(
                    h,
                    x_pre,
                    v0,
                    add_mask,
                    loop_idx=r,
                    use_cache=False,
                    enc_mem=enc_mem,
                    recent_states=recent_states,
                    read_state=read_state,
                )

            recent_states.append(h)
            if len(recent_states) > max_hist:
                recent_states = recent_states[-max_hist:]

            if r == mid_loop_idx:
                h_mid = h

        h_core_final = h
        out_final, _, _ = self.coda(
            h_core_final,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            use_cache=False,
        )
        hidden = self.final_norm(out_final)

        sequence_loss = None
        if self.pointer is not None:
            if any(x is not None for x in (ntp_ref_nll, mtp_ref_nll, ntp_weight_floor, mtp_weight_floor)):
                raise ValueError("Token reweighting is undefined for the exact copy sequence loss")
            if enc_mem is not None and enc_mem.sources is not None:
                logp = self.pointer.log_likelihood(hidden, ntp_labels, enc_mem, self.embedder, chunk_tokens)
                sequence_loss = -logp.sum() / (ntp_labels != -100).sum().clamp_min(1)

        main_loss, metrics = checkpointed_mtp_ce_loss(
            hidden,
            self.embedder,
            self.mtp_heads,
            ntp_labels if sequence_loss is None else torch.full_like(ntp_labels, -100),
            mtp_labels,
            mtp_weight=mtp_weight,
            chunk_tokens=chunk_tokens,
            use_checkpoint=self.training,
            ntp_ref_nll=ntp_ref_nll,
            mtp_ref_nll=mtp_ref_nll,
            ntp_weight_floor=ntp_weight_floor,
            mtp_weight_floor=mtp_weight_floor,
        )
        if sequence_loss is not None:
            main_loss = main_loss + sequence_loss
            metrics["ntp_valid_tokens"] = float((ntp_labels != -100).sum())
            metrics["sequence_loss"] = float(sequence_loss.detach())
        total_loss = main_loss

        # P4a: Loop-wise deep supervision at r_mid >= 2 (NTP-only for low overhead).
        if h_mid is not None and deep_sup_weight > 0.0:

            def _coda_norm(h_in: torch.Tensor) -> torch.Tensor:
                o_m, _, _ = self.coda(
                    h_in,
                    self.rope,
                    attn_mask=add_mask,
                    is_causal=(add_mask is None),
                    use_cache=False,
                )
                return self.final_norm(o_m)

            hidden_mid = checkpoint(_coda_norm, h_mid, use_reentrant=False) if self.training else _coda_norm(h_mid)
            mid_loss, _ = checkpointed_mtp_ce_loss(
                hidden_mid,
                self.embedder,
                self.mtp_heads,
                ntp_labels,
                mtp_labels=None,
                mtp_weight=0.0,
                chunk_tokens=chunk_tokens,
                use_checkpoint=self.training,
                ntp_ref_nll=ntp_ref_nll,
                ntp_weight_floor=ntp_weight_floor,
            )
            w_ds = min(max(deep_sup_weight, 0.0), 0.5)
            total_loss = (1.0 - w_ds) * total_loss + w_ds * mid_loss
            metrics["deep_sup_loss"] = float(mid_loss.detach().item())

        # P4b: Pre-Coda <reg_0..1> JEPA predicting detached Prelude suffix latent (keeping <reg_2..3> sharp for NTP).
        if (
            self.jepa_pred is not None
            and jepa_weight > 0.0
            and prefix_len is not None
            and prefix_len + self.cfg.num_register_slots < input_ids.shape[1]
        ):
            reg_count = min(2, max(1, self.cfg.num_register_slots - 2)) if self.cfg.num_register_slots >= 4 else 1
            h_reg = h_core_final[:, prefix_len : prefix_len + reg_count, :].mean(dim=1)
            suffix_start = prefix_len + self.cfg.num_register_slots
            suffix_end = min(input_ids.shape[1], suffix_start + 32)
            z_tgt = x_pre[:, suffix_start:suffix_end, :].detach().float().mean(dim=1)
            z_hat = self.jepa_pred(h_reg.float())
            cos_loss = (1.0 - F.cosine_similarity(z_hat, z_tgt, dim=-1)).mean()
            var_loss = (
                F.relu(1.0 - z_hat.std(dim=0, unbiased=False)).mean()
                if z_hat.shape[0] >= 2
                else torch.zeros((), device=z_hat.device, dtype=torch.float32)
            )
            jepa_loss = cos_loss + 0.05 * var_loss
            total_loss = total_loss + jepa_weight * jepa_loss
            metrics["jepa_loss"] = float(jepa_loss.detach().item())

        # Optional deep-loop fixed-point contraction (strictly gated to r_max >= 6).
        if h_prev_last is not None and fixed_point_weight > 0.0:
            fp_loss = (1.0 - F.cosine_similarity(h_core_final.float(), h_prev_last.detach().float(), dim=-1)).mean()
            total_loss = total_loss + fixed_point_weight * fp_loss
            metrics["fixed_point_loss"] = float(fp_loss.detach().item())

        # P1 Sleep / Memory-Copy InfoNCE dense key alignment when target_pos_ep_idx is supplied.
        # Align h_core_final (Loops 2..R), x_pre[:, q_pos, :] (Loop-0 cross-attention), and the
        # trailing Prelude prompt pool (exact match to encode_query_vector dense retrieval).
        if (
            infonce_weight > 0.0
            and enc_mem is not None
            and mem_batch is not None
            and mem_batch.target_pos_ep_idx is not None
        ):
            q_pos = (
                min(input_ids.shape[1] - 1, prefix_len + self.cfg.num_register_slots - 1)
                if prefix_len is not None
                else (input_ids.shape[1] - 1)
            )
            nce_core = self.compute_mem_infonce_loss(
                h_core_final[:, q_pos, :],
                enc_mem.k_ep_live,
                mem_batch.target_pos_ep_idx,
            )
            pre_end = (
                min(input_ids.shape[1], prefix_len)
                if (prefix_len is not None and prefix_len > 0)
                else (q_pos + 1)
            )
            pre_start = max(0, pre_end - 16)
            x_pre_pool = x_pre[:, pre_start:pre_end, :].mean(dim=1)
            nce_pre_pool = self.compute_mem_infonce_loss(
                x_pre_pool,
                enc_mem.k_ep_live,
                mem_batch.target_pos_ep_idx,
            )
            nce_pre_qpos = self.compute_mem_infonce_loss(
                x_pre[:, q_pos, :],
                enc_mem.k_ep_live,
                mem_batch.target_pos_ep_idx,
            )
            nce_loss = 0.50 * nce_core + 0.25 * nce_pre_pool + 0.25 * nce_pre_qpos
            total_loss = total_loss + infonce_weight * nce_loss
            metrics["infonce_loss"] = float(nce_loss.detach().item())
            metrics["infonce_pre_loss"] = float((0.5 * nce_pre_pool + 0.5 * nce_pre_qpos).detach().item())

        metrics["num_loops"] = float(r_max)
        metrics["loss"] = float(total_loss.detach().item())
        return total_loss, metrics


class _DepthAttnGraphBuffer:
    """Fixed-shape ring buffer for Loop-AttnRes inside inference CUDA Graph buckets."""

    def __init__(
        self, model: RecursiveSLM, batch_size: int, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        w = model.cfg.loop_attn_res_window
        self.window = w
        self.states = torch.zeros((batch_size, seq_len, 1 + w, model.cfg.d_model), device=device, dtype=dtype)
        self.mask = torch.full((1 + w,), float("-inf"), device=device, dtype=torch.float32)
        # Keep slots 0..1 unmasked during CUDA graph warmup/capture so softmax never hits all -inf.
        self.mask[:2].zero_()

    def compute_h_in(self, model: RecursiveSLM) -> torch.Tensor:
        assert model.depth_norm is not None and model.w_depth_q is not None
        return _depth_attn_mix(self.states, model.depth_norm, model.w_depth_q, mask_add=self.mask)

    def init_after_loop1(self, x_pre: torch.Tensor, h_out1: torch.Tensor) -> None:
        self.states[:, :, 0, :].copy_(x_pre)
        self.states[:, :, 1, :].copy_(h_out1)
        self.mask[:2].zero_()
        if self.window > 1:
            self.mask[2:].fill_(float("-inf"))

    def push_state(self, h_out: torch.Tensor, loop_completed_idx: int) -> None:
        slot = 1 + ((loop_completed_idx - 1) % self.window)
        self.states[:, :, slot, :].copy_(h_out)
        if loop_completed_idx <= self.window:
            self.mask[slot] = 0.0


class CUDAGraphCoreRunner:
    """Inference-only BS=1 CUDA Graph accelerator for fixed-bucket Looped Core execution.

    Captures Loop 1 (pre-merged W_entry) and Loop 2..R (shared W_core) as two tiny CUDA graphs
    per bucket length (128/256/512/1024), avoiding CPU launch overhead on RTX 3080.
    Never used during training backward (EFFICIENT_ATTENTION backward is not graph-capture safe).
    """

    def __init__(self, model: RecursiveSLM, *, seq_len: int, dtype: torch.dtype = torch.bfloat16) -> None:
        if model.cfg.unified:
            raise ValueError("Use eager execution for the unified model")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAGraphCoreRunner requires CUDA.")
        self.model = model
        self.seq_len = seq_len
        self.dtype = dtype
        self.device = next(model.parameters()).device
        if not self.device.type == "cuda":
            raise ValueError("Model must be on CUDA before capturing CUDAGraphCoreRunner.")

        model.eval()
        model.core.merge_entry_lora_for_inference()

        d = model.cfg.d_model
        n_kv = model.cfg.n_kv_heads
        dh = model.cfg.head_dim

        self._h_in = torch.empty((1, seq_len, d), device=self.device, dtype=dtype)
        self._x_pre = torch.empty((1, seq_len, d), device=self.device, dtype=dtype)
        self._v0 = torch.empty((1, n_kv, seq_len, dh), device=self.device, dtype=dtype)
        self._depth_buf = (
            _DepthAttnGraphBuffer(model, 1, seq_len, self.device, dtype) if model.cfg.use_loop_attn_res else None
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                _ = self._step_loop1()
                _ = self._step_loop_n()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        self._g_loop1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop1), torch.no_grad():
            self._h_out1 = self._step_loop1()

        self._g_loop_n = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop_n), torch.no_grad():
            self._h_out_n = self._step_loop_n()

    def _step_loop1(self) -> torch.Tensor:
        out, _ = self.model._core_loop_step(self._x_pre, self._x_pre, self._v0, None, loop_idx=0)
        return out

    def _step_loop_n(self) -> torch.Tensor:
        if self._depth_buf is not None:
            h_in = self._depth_buf.compute_h_in(self.model)
            alpha = self.model.value_residual_alpha(h_in.dtype)
            out, _, _ = self.model.core(
                h_in,
                self.model.rope,
                attn_mask=None,
                is_causal=True,
                use_entry_lora=False,
                v0=self._v0,
                v0_alpha=alpha,
            )
            return out
        out, _ = self.model._core_loop_step(self._h_in, self._x_pre, self._v0, None, loop_idx=1)
        return out

    @torch.no_grad()
    def run_core(self, x_pre: torch.Tensor, v0: torch.Tensor, *, num_loops: int) -> torch.Tensor:
        if x_pre.shape[:2] != (1, self.seq_len):
            raise ValueError(f"Expected (1, {self.seq_len}, d), got {tuple(x_pre.shape)}")
        self._x_pre.copy_(x_pre.to(self.dtype))
        self._v0.copy_(v0.to(self.dtype))
        self._g_loop1.replay()
        self._h_in.copy_(self._h_out1)
        if self._depth_buf is not None:
            self._depth_buf.init_after_loop1(self._x_pre, self._h_out1)
        for r in range(1, num_loops):
            self._g_loop_n.replay()
            self._h_in.copy_(self._h_out_n)
            if self._depth_buf is not None:
                self._depth_buf.push_state(self._h_out_n, r + 1)
        return self._h_in.clone()


class _PrefillGraphBucket:
    """Captured BS=1 CUDA Graph bucket for Prefix-LM/causal Looped Core prefill with KV cache & optional [MEM]."""

    def __init__(
        self,
        model: RecursiveSLM,
        *,
        seq_len: int,
        dtype: torch.dtype,
        with_mem: bool,
        k_mem: int,
    ) -> None:
        self.model = model
        self.seq_len = seq_len
        self.dtype = dtype
        self.with_mem = with_mem
        self.k_mem = k_mem
        self.device = next(model.parameters()).device

        cfg = model.cfg
        self.with_canon = cfg.use_canon_layers
        self.canon_k = cfg.canon_kernel_size
        self._x_pre = torch.empty((1, seq_len, cfg.d_model), device=self.device, dtype=dtype)
        self._h_in = torch.empty((1, seq_len, cfg.d_model), device=self.device, dtype=dtype)
        self._read_buffer = (
            self._h_in.new_zeros((1, seq_len, READ_RANK)) if with_mem and model.core.read_update is not None else None
        )
        self._v0 = torch.empty((1, cfg.n_kv_heads, seq_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._add_mask = torch.zeros((1, 1, seq_len, seq_len), device=self.device, dtype=dtype)
        self._depth_buf = (
            _DepthAttnGraphBuffer(model, 1, seq_len, self.device, dtype) if cfg.use_loop_attn_res else None
        )

        if self.with_canon and self.canon_k > 1:
            self._conv_offsets: torch.Tensor | None = torch.arange(
                self.canon_k - 1, device=self.device, dtype=torch.long
            )
            self._conv_end_pos: torch.Tensor | None = self._conv_offsets.clone() + seq_len
        else:
            self._conv_offsets = None
            self._conv_end_pos = None

        if with_mem:
            self._k_mem_entry = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._v_mem_entry = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._k_mem_core = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._v_mem_core = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._k_tok = torch.zeros((1, k_mem, cfg.mem_key_dim), device=self.device, dtype=torch.float32)
            self._tok_valid = torch.zeros((1, k_mem), device=self.device, dtype=torch.bool)
        else:
            self._k_mem_entry = None
            self._v_mem_entry = None
            self._k_mem_core = None
            self._v_mem_core = None
            self._k_tok = None
            self._tok_valid = None

        torch.cuda.synchronize(self.device)
        no_amp = torch.amp.autocast("cuda", enabled=False)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad(), no_amp:
            for _ in range(3):
                _ = self._step(loop_idx=0)
                _ = self._step(loop_idx=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._g_loop1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop1), torch.no_grad(), no_amp:
            self._h_out1, self._k_out1, self._v_out1, self._ca_out1, self._cc_out1 = self._step(loop_idx=0)

        self._g_loop_n = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop_n), torch.no_grad(), no_amp:
            self._h_out_n, self._k_out_n, self._v_out_n, self._ca_out_n, self._cc_out_n = self._step(loop_idx=1)
        torch.cuda.synchronize(self.device)

    def _step(
        self, *, loop_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if loop_idx == 0:
            h_in = self._x_pre
        elif self._depth_buf is not None:
            h_in = self._depth_buf.compute_h_in(self.model)
        else:
            beta = self.model.contractive_beta(self._h_in.dtype).view(1, 1, -1)
            h_in = (1.0 - beta) * self._h_in + beta * self._x_pre

        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        if self.with_mem:
            assert (
                self._k_mem_entry is not None
                and self._v_mem_entry is not None
                and self._k_mem_core is not None
                and self._v_mem_core is not None
                and self._k_tok is not None
                and self._tok_valid is not None
            )
            k_m = self._k_mem_entry if loop_idx == 0 else self._k_mem_core
            v_m = self._v_mem_entry if loop_idx == 0 else self._v_mem_core
            bias = self.model._compute_mem_bias_static(h_in, self._k_tok, self._tok_valid)
            mem_kv_bias = (k_m, v_m, bias, self.seq_len)

        alpha = self.model.value_residual_alpha(h_in.dtype)
        # First-pass capture ignores the buffer and overwrites it on every replay.
        read_state = ReadState(self._read_buffer if loop_idx else None)
        h_out, _, present, present_conv = self.model.core.forward_cached(
            h_in,
            self.model.rope,
            attn_mask=self._add_mask,
            is_causal=False,
            use_entry_lora=(loop_idx == 0),
            v0=self._v0,
            v0_alpha=alpha,
            past_kv=None,
            use_cache=True,
            mem_kv_bias=mem_kv_bias,
            read_state=read_state,
            conv_end_pos=self._conv_end_pos,
        )
        if self._read_buffer is not None:
            assert read_state.value is not None
            self._read_buffer.copy_(read_state.value)
        assert present is not None
        ca = present_conv[0] if present_conv is not None else None
        cc = present_conv[1] if present_conv is not None else None
        return h_out, present[0], present[1], ca, cc

    @torch.no_grad()
    def run(
        self,
        x_pre: torch.Tensor,
        v0: torch.Tensor,
        add_mask: torch.Tensor,
        *,
        num_loops: int,
        adaptive_eps: float | None = None,
        r_min: int | None = None,
        active_pos: int = -1,
        enc_mem: EncodedEpisodicMemory | None = None,
        conv_end_pos: int | None = None,
    ) -> tuple[
        torch.Tensor,
        list[tuple[torch.Tensor, torch.Tensor]],
        list[tuple[torch.Tensor, torch.Tensor]] | None,
        int,
    ]:
        self._x_pre.copy_(x_pre.to(self.dtype))
        self._v0.copy_(v0.to(self.dtype))
        self._add_mask.copy_(add_mask.to(self.dtype))
        if self._conv_end_pos is not None and self._conv_offsets is not None:
            eff_pos = self.seq_len if conv_end_pos is None else conv_end_pos
            torch.add(self._conv_offsets, eff_pos, out=self._conv_end_pos)
        if self.with_mem:
            assert (
                enc_mem is not None
                and self._k_mem_entry is not None
                and self._v_mem_entry is not None
                and self._k_mem_core is not None
                and self._v_mem_core is not None
                and self._k_tok is not None
                and self._tok_valid is not None
            )
            self._k_mem_entry.copy_(enc_mem.k_mem_entry.to(self.dtype))
            self._v_mem_entry.copy_(enc_mem.v_mem_entry.to(self.dtype))
            self._k_mem_core.copy_(enc_mem.k_mem_core.to(self.dtype))
            self._v_mem_core.copy_(enc_mem.v_mem_core.to(self.dtype))
            if enc_mem.k_tok_live is not None:
                k_tok = enc_mem.k_tok_live
            else:
                d_key = enc_mem.k_ep_live.shape[-1]
                k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(
                    1, self.k_mem, d_key
                )
            self._k_tok.copy_(k_tok)
            self._tok_valid.copy_(enc_mem.chunk_tok_valid)

        min_loops = r_min if r_min is not None else self.model.cfg.r_eval_min
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        core_convs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if self.with_canon else None

        prev_active = self._x_pre[:, active_pos, :].clone() if adaptive_eps is not None else None
        self._g_loop1.replay()
        core_kvs.append((self._k_out1.clone(), self._v_out1.clone()))
        if core_convs is not None and self._ca_out1 is not None and self._cc_out1 is not None:
            core_convs.append((self._ca_out1.clone(), self._cc_out1.clone()))
        self._h_in.copy_(self._h_out1)
        if self._depth_buf is not None:
            self._depth_buf.init_after_loop1(self._x_pre, self._h_out1)
        loops_run = 1

        if adaptive_eps is not None and loops_run >= min_loops and prev_active is not None:
            cos_sim = F.cosine_similarity(self._h_in[:, active_pos, :].float(), prev_active.float(), dim=-1)
            if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                return self._h_in.clone(), core_kvs, core_convs, loops_run

        for r in range(1, num_loops):
            prev_active = self._h_in[:, active_pos, :].clone() if adaptive_eps is not None else None
            self._g_loop_n.replay()
            core_kvs.append((self._k_out_n.clone(), self._v_out_n.clone()))
            if core_convs is not None and self._ca_out_n is not None and self._cc_out_n is not None:
                core_convs.append((self._ca_out_n.clone(), self._cc_out_n.clone()))
            self._h_in.copy_(self._h_out_n)
            if self._depth_buf is not None:
                self._depth_buf.push_state(self._h_out_n, r + 1)
            loops_run += 1
            if adaptive_eps is not None and loops_run >= min_loops and prev_active is not None:
                cos_sim = F.cosine_similarity(self._h_in[:, active_pos, :].float(), prev_active.float(), dim=-1)
                if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                    break

        return self._h_in.clone(), core_kvs, core_convs, loops_run


class _TailGraphBucket:
    """Captured CUDA Graph bucket for batched choice-suffix scoring over fixed-length cached prompt KV."""

    def __init__(
        self,
        model: RecursiveSLM,
        *,
        batch_size: int,
        tail_len: int,
        cache_len: int,
        dtype: torch.dtype,
        with_mem: bool,
        k_mem: int,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.tail_len = tail_len
        self.cache_len = cache_len
        self.dtype = dtype
        self.with_mem = with_mem
        self.k_mem = k_mem
        self.device = next(model.parameters()).device

        cfg = model.cfg
        self.with_canon = cfg.use_canon_layers
        rotary_half = model.rope.rotary_dim // 2
        self._x_pre = torch.empty((batch_size, tail_len, cfg.d_model), device=self.device, dtype=dtype)
        self._h_in = torch.empty((batch_size, tail_len, cfg.d_model), device=self.device, dtype=dtype)
        self._read_buffer = (
            self._h_in.new_zeros((batch_size, tail_len, READ_RANK))
            if with_mem and model.core.read_update is not None else None
        )
        self._v0 = torch.empty((batch_size, cfg.n_kv_heads, tail_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._past_k = torch.zeros((1, cfg.n_kv_heads, cache_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._past_v = torch.zeros((1, cfg.n_kv_heads, cache_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._add_mask = torch.zeros((1, 1, tail_len, cache_len + tail_len), device=self.device, dtype=dtype)
        self._cos = torch.ones((tail_len, rotary_half), device=self.device, dtype=dtype)
        self._sin = torch.zeros((tail_len, rotary_half), device=self.device, dtype=dtype)
        self._depth_buf = (
            _DepthAttnGraphBuffer(model, batch_size, tail_len, self.device, dtype) if cfg.use_loop_attn_res else None
        )

        if self.with_canon:
            conv_w = max(0, cfg.canon_kernel_size - 1)
            self._past_conv_a: torch.Tensor | None = torch.zeros(
                (1, cfg.d_model, conv_w), device=self.device, dtype=dtype
            )
            self._past_conv_c: torch.Tensor | None = torch.zeros(
                (1, cfg.d_model, conv_w), device=self.device, dtype=dtype
            )
        else:
            self._past_conv_a = None
            self._past_conv_c = None

        if with_mem:
            self._k_mem_entry = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._v_mem_entry = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._k_mem_core = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._v_mem_core = torch.zeros(
                (1, cfg.n_q_heads, k_mem + 1, cfg.head_dim), device=self.device, dtype=dtype
            )
            self._k_tok = torch.zeros((1, k_mem, cfg.mem_key_dim), device=self.device, dtype=torch.float32)
            self._tok_valid = torch.zeros((1, k_mem), device=self.device, dtype=torch.bool)
        else:
            self._k_mem_entry = None
            self._v_mem_entry = None
            self._k_mem_core = None
            self._v_mem_core = None
            self._k_tok = None
            self._tok_valid = None

        torch.cuda.synchronize(self.device)
        no_amp = torch.amp.autocast("cuda", enabled=False)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad(), no_amp:
            for _ in range(3):
                _ = self._step(loop_idx=0)
                _ = self._step(loop_idx=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._g_loop1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop1), torch.no_grad(), no_amp:
            self._h_out1 = self._step(loop_idx=0)

        self._g_loop_n = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop_n), torch.no_grad(), no_amp:
            self._h_out_n = self._step(loop_idx=1)
        torch.cuda.synchronize(self.device)

    def _step(self, *, loop_idx: int) -> torch.Tensor:
        if loop_idx == 0:
            h_in = self._x_pre
        elif self._depth_buf is not None:
            h_in = self._depth_buf.compute_h_in(self.model)
        else:
            beta = self.model.contractive_beta(self._h_in.dtype).view(1, 1, -1)
            h_in = (1.0 - beta) * self._h_in + beta * self._x_pre

        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        if self.with_mem:
            assert (
                self._k_mem_entry is not None
                and self._v_mem_entry is not None
                and self._k_mem_core is not None
                and self._v_mem_core is not None
                and self._k_tok is not None
                and self._tok_valid is not None
            )
            k_m = (self._k_mem_entry if loop_idx == 0 else self._k_mem_core).expand(self.batch_size, -1, -1, -1)
            v_m = (self._v_mem_entry if loop_idx == 0 else self._v_mem_core).expand(self.batch_size, -1, -1, -1)
            bias = self.model._compute_mem_bias_static(h_in, self._k_tok, self._tok_valid)
            mem_kv_bias = (k_m, v_m, bias, self.cache_len)

        alpha = self.model.value_residual_alpha(h_in.dtype)
        past_kv = (
            self._past_k.expand(self.batch_size, -1, -1, -1),
            self._past_v.expand(self.batch_size, -1, -1, -1),
        )
        past_conv = (
            (
                self._past_conv_a.expand(self.batch_size, -1, -1),
                self._past_conv_c.expand(self.batch_size, -1, -1),
            )
            if (self._past_conv_a is not None and self._past_conv_c is not None)
            else None
        )
        read_state = ReadState(self._read_buffer if loop_idx else None)
        h_out, _, _ = self.model.core(
            h_in,
            self.model.rope,
            attn_mask=self._add_mask,
            is_causal=False,
            use_entry_lora=(loop_idx == 0),
            v0=self._v0,
            v0_alpha=alpha,
            past_kv=past_kv,
            past_conv=past_conv,
            use_cache=False,
            mem_kv_bias=mem_kv_bias,
            read_state=read_state,
            rope_cos_sin=(self._cos, self._sin),
        )
        if self._read_buffer is not None:
            assert read_state.value is not None
            self._read_buffer.copy_(read_state.value)
        return h_out

    @torch.no_grad()
    def run(
        self,
        x_pre: torch.Tensor,
        v0: torch.Tensor,
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        add_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        num_loops: int,
        enc_mem: EncodedEpisodicMemory | None = None,
        core_convs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        self._x_pre.copy_(x_pre.to(self.dtype))
        self._v0.copy_(v0.to(self.dtype))
        self._add_mask.copy_(add_mask.to(self.dtype))
        self._cos.copy_(cos.to(self.dtype))
        self._sin.copy_(sin.to(self.dtype))
        if self.with_mem:
            assert (
                enc_mem is not None
                and self._k_mem_entry is not None
                and self._v_mem_entry is not None
                and self._k_mem_core is not None
                and self._v_mem_core is not None
                and self._k_tok is not None
                and self._tok_valid is not None
            )
            self._k_mem_entry.copy_(enc_mem.k_mem_entry.to(self.dtype))
            self._v_mem_entry.copy_(enc_mem.v_mem_entry.to(self.dtype))
            self._k_mem_core.copy_(enc_mem.k_mem_core.to(self.dtype))
            self._v_mem_core.copy_(enc_mem.v_mem_core.to(self.dtype))
            if enc_mem.k_tok_live is not None:
                k_tok = enc_mem.k_tok_live
            else:
                d_key = enc_mem.k_ep_live.shape[-1]
                k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(
                    1, self.k_mem, d_key
                )
            self._k_tok.copy_(k_tok)
            self._tok_valid.copy_(enc_mem.chunk_tok_valid)

        self._past_k.copy_(core_kvs[0][0].to(self.dtype))
        self._past_v.copy_(core_kvs[0][1].to(self.dtype))
        if self._past_conv_a is not None and self._past_conv_c is not None and core_convs is not None:
            self._past_conv_a.copy_(core_convs[0][0].to(self.dtype))
            self._past_conv_c.copy_(core_convs[0][1].to(self.dtype))
        self._g_loop1.replay()
        self._h_in.copy_(self._h_out1)
        if self._depth_buf is not None:
            self._depth_buf.init_after_loop1(self._x_pre, self._h_out1)

        for r in range(1, num_loops):
            self._past_k.copy_(core_kvs[r][0].to(self.dtype))
            self._past_v.copy_(core_kvs[r][1].to(self.dtype))
            if self._past_conv_a is not None and self._past_conv_c is not None and core_convs is not None:
                self._past_conv_a.copy_(core_convs[r][0].to(self.dtype))
                self._past_conv_c.copy_(core_convs[r][1].to(self.dtype))
            self._g_loop_n.replay()
            self._h_in.copy_(self._h_out_n)
            if self._depth_buf is not None:
                self._depth_buf.push_state(self._h_out_n, r + 1)

        return self._h_in.clone()


class CUDAGraphEvalRunner:
    """Lazy fixed-bucket CUDA Graph manager for fast M1/M2/M3 evaluation (Prefix-LM, KV cache, [MEM])."""

    PREFILL_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024)
    TAIL_BATCH_BUCKETS: tuple[int, ...] = (4, 8)
    TAIL_LEN_BUCKETS: tuple[int, ...] = (4, 8)

    def __init__(self, model: RecursiveSLM, *, dtype: torch.dtype = torch.bfloat16) -> None:
        if model.cfg.unified:
            raise ValueError("Use eager execution for the unified model")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDAGraphEvalRunner requires CUDA.")
        self.model = model
        self.dtype = dtype
        self.device = next(model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("Model must be on CUDA before initializing CUDAGraphEvalRunner.")
        model.eval()
        model.core.merge_entry_lora_for_inference()
        self._prefill_cache: dict[tuple[int, bool, int], _PrefillGraphBucket] = {}
        self._tail_cache: dict[tuple[int, int, int, bool, int], _TailGraphBucket] = {}

    @classmethod
    def pick_prefill_bucket(cls, seq_len: int) -> int | None:
        for b in cls.PREFILL_BUCKETS:
            if seq_len <= b:
                return b
        return None

    @classmethod
    def pick_tail_buckets(cls, batch_size: int, tail_len: int) -> tuple[int, int] | None:
        b_out = next((b for b in cls.TAIL_BATCH_BUCKETS if batch_size <= b), None)
        t_out = next((t for t in cls.TAIL_LEN_BUCKETS if tail_len <= t), None)
        if b_out is None or t_out is None:
            return None
        return b_out, t_out

    def get_prefill_bucket(self, seq_len: int, *, with_mem: bool, k_mem: int = 0) -> _PrefillGraphBucket:
        key = (seq_len, with_mem, k_mem if with_mem else 0)
        bucket = self._prefill_cache.get(key)
        if bucket is None:
            bucket = _PrefillGraphBucket(
                self.model, seq_len=seq_len, dtype=self.dtype, with_mem=with_mem, k_mem=k_mem if with_mem else 0
            )
            self._prefill_cache[key] = bucket
        return bucket

    def get_tail_bucket(
        self, batch_size: int, tail_len: int, cache_len: int, *, with_mem: bool, k_mem: int = 0
    ) -> _TailGraphBucket:
        key = (batch_size, tail_len, cache_len, with_mem, k_mem if with_mem else 0)
        bucket = self._tail_cache.get(key)
        if bucket is None:
            bucket = _TailGraphBucket(
                self.model,
                batch_size=batch_size,
                tail_len=tail_len,
                cache_len=cache_len,
                dtype=self.dtype,
                with_mem=with_mem,
                k_mem=k_mem if with_mem else 0,
            )
            self._tail_cache[key] = bucket
        return bucket
