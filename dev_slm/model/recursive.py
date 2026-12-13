"""M1 Recursive SLM (Prelude -> Looped Core x R -> Coda) with Entry-Only LoRA, V_0, Lerp & CUDAGraph."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dev_slm.config import RecursiveSlmConfig
from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    allow_mask_to_additive,
    checkpointed_mtp_ce_loss,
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


class RecursiveSLM(nn.Module):
    """Locked M1 Prelude -> Looped Core x R -> Coda architecture (2M / 5M / 10M)."""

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
        return muon, adamw_decay, adamw_no_decay

    def contractive_beta(self, dtype: torch.dtype) -> torch.Tensor:
        return (0.25 * torch.sigmoid(self.g_beta)).to(dtype=dtype)

    def value_residual_alpha(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.sigmoid(self.g_alpha).to(dtype=dtype)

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
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        # Skip contractive lerp on loop 0 (exact identity since h^(0) == x_pre).
        if loop_idx == 0:
            h_in = x_pre
        else:
            beta = self.contractive_beta(h.dtype).view(1, 1, -1)
            h_in = (1.0 - beta) * h + beta * x_pre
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
    ) -> tuple[torch.Tensor, RecursiveKVCache | None, int]:
        """Run Prelude -> Core x R -> Coda -> Final RMSNorm.

        Returns `(hidden, next_cache, loops_executed)`.
        """
        default_loops = past_cache.num_loops if past_cache is not None else self.cfg.r_train_max
        r_max = num_loops if num_loops is not None else default_loops
        if past_cache is not None and r_max > past_cache.num_loops:
            raise ValueError(f"Requested num_loops={r_max} exceeds cached prompt depth {past_cache.num_loops}")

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
                    out_h, _ = self._core_loop_step(h_cur, xp, v_init, add_mask, loop_idx=r_i)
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        hidden, _, loops_run = self.forward_hidden(
            input_ids,
            num_loops=num_loops,
            attention_allow_mask=attention_allow_mask,
            checkpoint_loops=checkpoint_loops and self.training,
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
