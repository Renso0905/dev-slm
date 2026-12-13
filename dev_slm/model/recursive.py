"""M1/M2 Recursive SLM (Prelude -> Looped Core x R -> Coda) with Entry-Only LoRA, V_0, Lerp & Episodic Memory."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dev_slm.config import RecursiveSlmConfig
from dev_slm.memory.batcher import EpisodicMemoryBatch
from dev_slm.memory.store import TokenIdEpisodicStore
from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    allow_mask_to_additive,
    checkpointed_mtp_ce_loss,
    expand_kv_heads,
)


@dataclass
class RecursiveKVCache:
    """Per-loop KV caches for synchronous prompt prefill + equal-depth candidate choice scoring."""

    prelude_kv: tuple[torch.Tensor, torch.Tensor]
    core_kvs: list[tuple[torch.Tensor, torch.Tensor]]  # length == num_loops
    coda_kv: tuple[torch.Tensor, torch.Tensor]
    num_loops: int

    def expand_batch(self, batch_size: int) -> RecursiveKVCache:
        """Broadcast a BS=1 prompt cache across N_choices candidates without copying underlying storage."""

        def _exp(kv: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            return (kv[0].expand(batch_size, -1, -1, -1), kv[1].expand(batch_size, -1, -1, -1))

        return RecursiveKVCache(
            prelude_kv=_exp(self.prelude_kv),
            core_kvs=[_exp(kv) for kv in self.core_kvs],
            coda_kv=_exp(self.coda_kv),
            num_loops=self.num_loops,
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

    def expand_batch(self, batch_size: int) -> EncodedEpisodicMemory:
        """Broadcast a BS=1 encoded eval memory buffer across N_choices candidates."""
        if self.n_chunks != 1:
            raise ValueError("expand_batch expects single-chunk eval memory (n_chunks == 1)")
        return EncodedEpisodicMemory(
            k_ep_live=self.k_ep_live,
            k_mem_entry=self.k_mem_entry.expand(batch_size, -1, -1, -1),
            v_mem_entry=self.v_mem_entry.expand(batch_size, -1, -1, -1),
            k_mem_core=self.k_mem_core.expand(batch_size, -1, -1, -1),
            v_mem_core=self.v_mem_core.expand(batch_size, -1, -1, -1),
            chunk_tok_ep_idx=self.chunk_tok_ep_idx.expand(batch_size, -1),
            chunk_tok_valid=self.chunk_tok_valid.expand(batch_size, -1),
            chunk_size=self.chunk_size,
            n_chunks=1,
        )


class RecursiveSLM(nn.Module):
    """Locked M1/M2 Prelude -> Looped Core x R -> Coda architecture (2M / 5M / 10M)."""

    def __init__(self, cfg: RecursiveSlmConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        self.embedder = TiedFactorizedEmbedding(cfg.vocab_size, cfg.d_emb, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, max_seq_len=cfg.max_seq_len)

        self.prelude = TransformerBlock(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=0,
        )
        self.core = TransformerBlock(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=cfg.lora_rank,
        )
        self.coda = TransformerBlock(
            d_model=cfg.d_model,
            d_ff=cfg.d_ff,
            n_q_heads=cfg.n_q_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            lora_rank=0,
        )

        # Bounded Value Residual gate: alpha_h = sigmoid(g_alpha) in (0, 1).
        self.g_alpha = nn.Parameter(torch.zeros(cfg.n_kv_heads))
        # Per-channel contractive lerp anchor: beta = 0.25 * sigmoid(g_beta) in (0, 0.25), init ~0.10.
        self.g_beta = nn.Parameter(torch.full((cfg.d_model,), -0.4))

        # Optional M2 Token-ID Episodic Memory parameters (exact match to estimate_recursive_params).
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
        else:
            self.w_q_mem = None
            self.w_k_mem = None
            self.mem_seg_emb = None
            self.k_null = None
            self.g_tau = None

        self.final_norm = FastRMSNorm(cfg.d_model)
        self.mtp_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_emb, bias=False) for _ in range(cfg.mtp_aux_heads)]
        )
        for head in self.mtp_heads:
            nn.init.normal_(head.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))

    def inference_parameters(self) -> list[nn.Parameter]:
        """All parameters retained at inference (excludes train-only MTP heads)."""
        mtp_ids = {id(p) for p in self.mtp_heads.parameters()}
        return [p for p in self.parameters() if id(p) not in mtp_ids]

    def parameter_groups_for_optim(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Return (muon_params, adamw_decay_params, adamw_no_decay_params)."""
        muon: list[nn.Parameter] = [
            *self.prelude.muon_parameters(),
            *self.core.muon_parameters(),
            *self.coda.muon_parameters(),
        ]
        adamw_decay: list[nn.Parameter] = [
            self.embedder.p_in.weight,
            *self.core.adamw_decay_parameters(),
            *[h.weight for h in self.mtp_heads],
        ]
        adamw_no_decay: list[nn.Parameter] = [
            self.embedder.emb.weight,
            self.embedder.emb_norm.weight,
            self.embedder.logit_gain,
            *self.prelude.adamw_no_decay_parameters(),
            *self.core.adamw_no_decay_parameters(),
            *self.coda.adamw_no_decay_parameters(),
            self.g_alpha,
            self.g_beta,
            self.final_norm.weight,
        ]
        if self.cfg.use_episodic_memory:
            assert self.w_q_mem is not None and self.w_k_mem is not None
            assert self.mem_seg_emb is not None and self.k_null is not None and self.g_tau is not None
            adamw_decay.extend([self.w_q_mem.weight, self.w_k_mem.weight])
            adamw_no_decay.extend([self.mem_seg_emb, self.k_null, self.g_tau])
        return muon, adamw_decay, adamw_no_decay

    def contractive_beta(self, dtype: torch.dtype) -> torch.Tensor:
        return (0.25 * torch.sigmoid(self.g_beta)).to(dtype=dtype)

    def value_residual_alpha(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.sigmoid(self.g_alpha).to(dtype=dtype)

    def mem_temperature(self) -> torch.Tensor:
        assert self.g_tau is not None
        return 10.0 * torch.sigmoid(self.g_tau.float())

    def encode_episodic_memory(self, mem_batch: EpisodicMemoryBatch) -> EncodedEpisodicMemory:
        """Re-encode unique episodes ONCE via bidir Prelude and precompute K_mem/V_mem + [NULL_MEM]."""
        if not self.cfg.use_episodic_memory:
            raise RuntimeError("encode_episodic_memory called on an M1 model with use_episodic_memory=False.")
        assert self.w_k_mem is not None and self.mem_seg_emb is not None and self.k_null is not None

        u_ids = mem_batch.unique_ep_ids  # [U, L_ep]
        u_mask = mem_batch.unique_ep_mask  # [U, L_ep]
        u_count, ep_len = u_ids.shape

        # Intra-episode bidirectional Prelude pass (pad rows keep self-attention to avoid NaN softmax).
        eye = torch.eye(ep_len, device=u_ids.device, dtype=torch.bool).unsqueeze(0)
        bidir_allow = (u_mask.unsqueeze(2) & u_mask.unsqueeze(1)) | eye
        x0_ep = self.embedder.embed(u_ids)
        bidir_add = allow_mask_to_additive(bidir_allow, dtype=x0_ep.dtype)
        x_ep, _, _ = self.prelude(x0_ep, self.rope, attn_mask=bidir_add, is_causal=False)

        # Live normalized episode keys in fp32 for stable cosine similarity gradients.
        mask_f = u_mask.unsqueeze(-1).float()
        ep_mean = (x_ep.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        k_ep_live = F.normalize(F.linear(ep_mean, self.w_k_mem.weight.float()), dim=-1)

        # Tag with [MEM] segment embedding and project K/V ONCE for Loop 1 and Loops 2..R.
        x_ep_tagged = x_ep + self.mem_seg_emb.to(x_ep.dtype).view(1, 1, -1)
        k_u_entry, v_u_entry = self.core.project_mem_kv(x_ep_tagged, use_entry_lora=True)
        k_u_core, v_u_core = self.core.project_mem_kv(x_ep_tagged, use_entry_lora=False)

        bsz, n_chunks, k_mem = mem_batch.chunk_tok_flat_idx.shape
        bn = bsz * n_chunks
        flat_idx = mem_batch.chunk_tok_flat_idx.reshape(bn * k_mem)
        n_kv, dh = self.cfg.n_kv_heads, self.cfg.head_dim
        n_rep = self.cfg.n_q_heads // n_kv

        k_null_norm = self.core.k_norm(self.k_null).to(k_u_core.dtype).view(1, n_kv, 1, dh).expand(bn, -1, -1, -1)
        v_null_zero = torch.zeros((bn, n_kv, 1, dh), device=x_ep.device, dtype=v_u_core.dtype)

        def _gather_with_null(k_u: torch.Tensor, v_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            k_g = k_u.reshape(u_count * ep_len, n_kv, dh).index_select(0, flat_idx)
            v_g = v_u.reshape(u_count * ep_len, n_kv, dh).index_select(0, flat_idx)
            k_g = k_g.view(bn, k_mem, n_kv, dh).transpose(1, 2)  # [bn, H_kv, K_mem, Dh]
            v_g = v_g.view(bn, k_mem, n_kv, dh).transpose(1, 2)
            k_all = torch.cat([k_g, k_null_norm], dim=2)
            v_all = torch.cat([v_g, v_null_zero], dim=2)
            return expand_kv_heads(k_all, n_rep), expand_kv_heads(v_all, n_rep)

        k_entry_exp, v_entry_exp = _gather_with_null(k_u_entry, v_u_entry)
        k_core_exp, v_core_exp = _gather_with_null(k_u_core, v_u_core)

        return EncodedEpisodicMemory(
            k_ep_live=k_ep_live,
            k_mem_entry=k_entry_exp,
            v_mem_entry=v_entry_exp,
            k_mem_core=k_core_exp,
            v_mem_core=v_core_exp,
            chunk_tok_ep_idx=mem_batch.chunk_tok_ep_idx.reshape(bn, k_mem),
            chunk_tok_valid=mem_batch.chunk_tok_valid.reshape(bn, k_mem),
            chunk_size=mem_batch.chunk_size,
            n_chunks=n_chunks,
        )

    def _compute_mem_bias_static(
        self, h_in: torch.Tensor, k_tok: torch.Tensor, tok_valid: torch.Tensor
    ) -> torch.Tensor:
        """Single-chunk causal score(q_live, k_tok) bias with 0.0 on [NULL_MEM] (CUDA-graph safe)."""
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
        return torch.cat([bias_mem, null_col], dim=-1).unsqueeze(1).to(h_in.dtype)

    def _compute_mem_bias(self, h_in: torch.Tensor, enc_mem: EncodedEpisodicMemory) -> torch.Tensor:
        """Compute per-token causal score(q_live, k_ep_live) bias with 0.0 on [NULL_MEM] slot."""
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
        d_key = enc_mem.k_ep_live.shape[-1]
        k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(bn, k_mem, d_key)
        cos_sim = torch.bmm(q_chunked, k_tok.transpose(1, 2))  # [bn, c_eff, K_mem]
        tau = self.mem_temperature()
        bias_mem = cos_sim * tau
        invalid = ~enc_mem.chunk_tok_valid.unsqueeze(1)  # [bn, 1, K_mem]
        bias_mem = bias_mem.masked_fill(invalid, float("-inf"))
        null_col = torch.zeros((bn, c_eff, 1), device=h_in.device, dtype=bias_mem.dtype)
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
            )
            mf = mask_t.unsqueeze(-1).float()
            ep_mean = (x_ep.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            keys = F.normalize(F.linear(ep_mean, self.w_k_mem.weight.float()), dim=-1).cpu().numpy()
            for eid, vec in zip(batch_ids, keys, strict=True):
                store.set_dense_key(eid, vec)
        if was_training:
            self.train()
        return len(eids)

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
        # Skip contractive lerp on loop 0 (exact identity since h^(0) == x_pre).
        if loop_idx == 0:
            h_in = x_pre
        else:
            beta = self.contractive_beta(h.dtype).view(1, 1, -1)
            h_in = (1.0 - beta) * h + beta * x_pre

        mem_kv_bias: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        if enc_mem is not None:
            k_m = enc_mem.k_mem_entry if loop_idx == 0 else enc_mem.k_mem_core
            v_m = enc_mem.v_mem_entry if loop_idx == 0 else enc_mem.v_mem_core
            bias = self._compute_mem_bias(h_in, enc_mem)
            mem_kv_bias = (k_m, v_m, bias, enc_mem.chunk_size)

        alpha = self.value_residual_alpha(h_in.dtype)
        h_out, _, present = self.core(
            h_in,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            use_entry_lora=(loop_idx == 0),
            v0=v0,
            v0_alpha=alpha,
            past_kv=past_kv,
            use_cache=use_cache,
            mem_kv_bias=mem_kv_bias,
        )
        return h_out, present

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
    ) -> tuple[torch.Tensor, RecursiveKVCache | None, int]:
        """Run Prelude -> Core x R (optionally with chunked [MEM]) -> Coda -> Final RMSNorm."""
        default_loops = past_cache.num_loops if past_cache is not None else self.cfg.r_train_max
        r_max = num_loops if num_loops is not None else default_loops
        if past_cache is not None and r_max > past_cache.num_loops:
            raise ValueError(f"Requested num_loops={r_max} exceeds cached prompt depth {past_cache.num_loops}")

        enc_mem = encoded_mem
        if enc_mem is None and mem_batch is not None and self.cfg.use_episodic_memory:
            enc_mem = self.encode_episodic_memory(mem_batch)

        x0 = self.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x0.dtype) if attention_allow_mask is not None else None
        )

        x_pre, v0, pre_kv = self.prelude(
            x0,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            return_v0=True,
            past_kv=past_cache.prelude_kv if past_cache is not None else None,
            use_cache=use_cache,
        )
        assert v0 is not None

        h = x_pre
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        min_loops = r_min if r_min is not None else self.cfg.r_eval_min
        loops_run = 0

        for r in range(r_max):
            prev_active = h[:, active_pos, :] if adaptive_eps is not None else None
            past_core = past_cache.core_kvs[r] if past_cache is not None else None

            if checkpoint_loops and self.training and not use_cache and r_max > 2:

                def _fn(h_cur: torch.Tensor, xp: torch.Tensor, v_init: torch.Tensor, r_i: int = r) -> torch.Tensor:
                    out_h, _ = self._core_loop_step(h_cur, xp, v_init, add_mask, loop_idx=r_i, enc_mem=enc_mem)
                    return out_h

                h = checkpoint(_fn, h, x_pre, v0, use_reentrant=False)
                present_core = None
            else:
                h, present_core = self._core_loop_step(
                    h,
                    x_pre,
                    v0,
                    add_mask,
                    loop_idx=r,
                    past_kv=past_core,
                    use_cache=use_cache,
                    enc_mem=enc_mem,
                )

            if use_cache and present_core is not None:
                core_kvs.append(present_core)
            loops_run = r + 1

            # Scale-invariant cosine convergence early exit strictly on active position(s).
            if adaptive_eps is not None and not self.training and loops_run >= min_loops and prev_active is not None:
                cur_active = h[:, active_pos, :]
                cos_sim = F.cosine_similarity(cur_active.float(), prev_active.float(), dim=-1)
                if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                    break

        out, _, coda_kv = self.coda(
            h,
            self.rope,
            attn_mask=add_mask,
            is_causal=(add_mask is None),
            past_kv=past_cache.coda_kv if past_cache is not None else None,
            use_cache=use_cache,
        )
        next_cache = (
            RecursiveKVCache(prelude_kv=pre_kv, core_kvs=core_kvs, coda_kv=coda_kv, num_loops=loops_run)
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        hidden, _, loops_run = self.forward_hidden(
            input_ids,
            num_loops=num_loops,
            attention_allow_mask=attention_allow_mask,
            checkpoint_loops=checkpoint_loops and self.training,
            mem_batch=mem_batch,
        )
        loss, metrics = checkpointed_mtp_ce_loss(
            hidden,
            self.embedder,
            self.mtp_heads,
            ntp_labels,
            mtp_labels,
            mtp_weight=mtp_weight,
            chunk_tokens=chunk_tokens,
            use_checkpoint=self.training,
        )
        metrics["num_loops"] = float(loops_run)
        return loss, metrics


class CUDAGraphCoreRunner:
    """Inference-only BS=1 CUDA Graph accelerator for fixed-bucket Looped Core execution.

    Captures Loop 1 (pre-merged W_entry) and Loop 2..R (shared W_core) as two tiny CUDA graphs
    per bucket length (128/256/512/1024), avoiding CPU launch overhead on RTX 3080.
    Never used during training backward (EFFICIENT_ATTENTION backward is not graph-capture safe).
    """

    def __init__(self, model: RecursiveSLM, *, seq_len: int, dtype: torch.dtype = torch.bfloat16) -> None:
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

        # Warmup on side stream before capture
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
        for _ in range(1, num_loops):
            self._g_loop_n.replay()
            self._h_in.copy_(self._h_out_n)
        return self._h_in.clone()


class _PrefillGraphBucket:
    """Captured BS=1 CUDA Graph bucket for Prefix-LM/causal Looped Core prefill with KV cache & optional M2 [MEM]."""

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
        self._x_pre = torch.empty((1, seq_len, cfg.d_model), device=self.device, dtype=dtype)
        self._h_in = torch.empty((1, seq_len, cfg.d_model), device=self.device, dtype=dtype)
        self._v0 = torch.empty((1, cfg.n_kv_heads, seq_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._add_mask = torch.zeros((1, 1, seq_len, seq_len), device=self.device, dtype=dtype)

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

        # Disable autocast during graph capture so PyTorch never bakes ephemeral autocast-cache
        # weight pointers into the captured graph; static buffers already carry `self.dtype`.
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
            self._h_out1, self._k_out1, self._v_out1 = self._step(loop_idx=0)

        self._g_loop_n = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_loop_n), torch.no_grad(), no_amp:
            self._h_out_n, self._k_out_n, self._v_out_n = self._step(loop_idx=1)
        torch.cuda.synchronize(self.device)

    def _step(self, *, loop_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if loop_idx == 0:
            h_in = self._x_pre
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
        h_out, _, present = self.model.core(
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
        )
        assert present is not None
        return h_out, present[0], present[1]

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
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int]:
        self._x_pre.copy_(x_pre.to(self.dtype))
        self._v0.copy_(v0.to(self.dtype))
        self._add_mask.copy_(add_mask.to(self.dtype))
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
            d_key = enc_mem.k_ep_live.shape[-1]
            k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(1, self.k_mem, d_key)
            self._k_tok.copy_(k_tok)
            self._tok_valid.copy_(enc_mem.chunk_tok_valid)

        min_loops = r_min if r_min is not None else self.model.cfg.r_eval_min
        core_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

        prev_active = self._x_pre[:, active_pos, :].clone() if adaptive_eps is not None else None
        self._g_loop1.replay()
        core_kvs.append((self._k_out1.clone(), self._v_out1.clone()))
        self._h_in.copy_(self._h_out1)
        loops_run = 1

        if adaptive_eps is not None and loops_run >= min_loops and prev_active is not None:
            cos_sim = F.cosine_similarity(self._h_in[:, active_pos, :].float(), prev_active.float(), dim=-1)
            if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                return self._h_in.clone(), core_kvs, loops_run

        for _ in range(1, num_loops):
            prev_active = self._h_in[:, active_pos, :].clone() if adaptive_eps is not None else None
            self._g_loop_n.replay()
            core_kvs.append((self._k_out_n.clone(), self._v_out_n.clone()))
            self._h_in.copy_(self._h_out_n)
            loops_run += 1
            if adaptive_eps is not None and loops_run >= min_loops and prev_active is not None:
                cos_sim = F.cosine_similarity(self._h_in[:, active_pos, :].float(), prev_active.float(), dim=-1)
                if bool(torch.all((1.0 - cos_sim) < adaptive_eps).item()):
                    break

        return self._h_in.clone(), core_kvs, loops_run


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
        self._x_pre = torch.empty((batch_size, tail_len, cfg.d_model), device=self.device, dtype=dtype)
        self._h_in = torch.empty((batch_size, tail_len, cfg.d_model), device=self.device, dtype=dtype)
        self._v0 = torch.empty((batch_size, cfg.n_kv_heads, tail_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._past_k = torch.zeros((1, cfg.n_kv_heads, cache_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._past_v = torch.zeros((1, cfg.n_kv_heads, cache_len, cfg.head_dim), device=self.device, dtype=dtype)
        self._add_mask = torch.zeros((1, 1, tail_len, cache_len + tail_len), device=self.device, dtype=dtype)
        self._cos = torch.ones((tail_len, cfg.head_dim // 2), device=self.device, dtype=dtype)
        self._sin = torch.zeros((tail_len, cfg.head_dim // 2), device=self.device, dtype=dtype)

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

        # Disable autocast during graph capture (static buffers already carry `self.dtype`).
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
        h_out, _, _ = self.model.core(
            h_in,
            self.model.rope,
            attn_mask=self._add_mask,
            is_causal=False,
            use_entry_lora=(loop_idx == 0),
            v0=self._v0,
            v0_alpha=alpha,
            past_kv=past_kv,
            use_cache=False,
            mem_kv_bias=mem_kv_bias,
            rope_cos_sin=(self._cos, self._sin),
        )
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
            d_key = enc_mem.k_ep_live.shape[-1]
            k_tok = enc_mem.k_ep_live.index_select(0, enc_mem.chunk_tok_ep_idx.reshape(-1)).view(1, self.k_mem, d_key)
            self._k_tok.copy_(k_tok)
            self._tok_valid.copy_(enc_mem.chunk_tok_valid)

        self._past_k.copy_(core_kvs[0][0].to(self.dtype))
        self._past_v.copy_(core_kvs[0][1].to(self.dtype))
        self._g_loop1.replay()
        self._h_in.copy_(self._h_out1)

        for r in range(1, num_loops):
            self._past_k.copy_(core_kvs[r][0].to(self.dtype))
            self._past_v.copy_(core_kvs[r][1].to(self.dtype))
            self._g_loop_n.replay()
            self._h_in.copy_(self._h_out_n)

        return self._h_in.clone()


class CUDAGraphEvalRunner:
    """Lazy fixed-bucket CUDA Graph manager for fast M1/M2 evaluation (Prefix-LM, KV cache, M2 [MEM])."""

    PREFILL_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024)
    TAIL_BATCH_BUCKETS: tuple[int, ...] = (4, 8)
    TAIL_LEN_BUCKETS: tuple[int, ...] = (4, 8)

    def __init__(self, model: RecursiveSLM, *, dtype: torch.dtype = torch.bfloat16) -> None:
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
