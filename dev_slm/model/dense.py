"""Iso-parameter M0 Dense Transformer Baseline (M0-2M / M0-5M / M0-10M)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from dev_slm.config import DenseBaselineConfig
from dev_slm.model.layers import (
    FastRMSNorm,
    RotaryEmbedding,
    TiedFactorizedEmbedding,
    TransformerBlock,
    allow_mask_to_additive,
    checkpointed_mtp_ce_loss,
)

DenseKVCache = list[tuple[torch.Tensor, torch.Tensor]]


class DenseBaselineLM(nn.Module):
    """Locked M0 dense baseline matching M1 embeddings, GQA, QK-Norm, SwiGLU, and MTP k=4."""

    def __init__(self, cfg: DenseBaselineConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embedder = TiedFactorizedEmbedding(cfg.vocab_size, cfg.d_emb, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, max_seq_len=cfg.max_seq_len)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=cfg.d_model,
                    d_ff=cfg.d_ff,
                    n_q_heads=cfg.n_q_heads,
                    n_kv_heads=cfg.n_kv_heads,
                    head_dim=cfg.head_dim,
                    lora_rank=0,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = FastRMSNorm(cfg.d_model)
        self.mtp_heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, cfg.d_emb, bias=False) for _ in range(cfg.mtp_aux_heads)]
        )
        for head in self.mtp_heads:
            nn.init.normal_(head.weight, mean=0.0, std=1.0 / math.sqrt(cfg.d_model))

    def inference_parameters(self) -> list[nn.Parameter]:
        """All parameters retained at inference (excludes train-only MTP projections)."""
        mtp_ids = {id(p) for p in self.mtp_heads.parameters()}
        return [p for p in self.parameters() if id(p) not in mtp_ids]

    def parameter_groups_for_optim(self) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Return (muon_params, adamw_decay_params, adamw_no_decay_params)."""
        muon: list[nn.Parameter] = []
        adamw_decay: list[nn.Parameter] = [self.embedder.p_in.weight, *[h.weight for h in self.mtp_heads]]
        adamw_no_decay: list[nn.Parameter] = [
            self.embedder.emb.weight,
            self.embedder.emb_norm.weight,
            self.embedder.logit_gain,
            self.final_norm.weight,
        ]
        for blk in self.blocks:
            muon.extend(blk.muon_parameters())
            adamw_no_decay.extend(blk.adamw_no_decay_parameters())
        return muon, adamw_decay, adamw_no_decay

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        attention_allow_mask: torch.Tensor | None = None,
        past_kvs: DenseKVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, DenseKVCache | None]:
        x = self.embedder.embed(input_ids)
        add_mask = (
            allow_mask_to_additive(attention_allow_mask, dtype=x.dtype) if attention_allow_mask is not None else None
        )
        next_kvs: DenseKVCache | None = [] if use_cache else None
        for idx, blk in enumerate(self.blocks):
            past = past_kvs[idx] if past_kvs is not None else None
            x, _, present = blk(
                x,
                self.rope,
                attn_mask=add_mask,
                is_causal=(add_mask is None),
                past_kv=past,
                use_cache=use_cache,
            )
            if next_kvs is not None and present is not None:
                next_kvs.append(present)
        return self.final_norm(x), next_kvs

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        attention_allow_mask: torch.Tensor | None = None,
        past_kvs: DenseKVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, DenseKVCache | None]:
        hidden, next_kvs = self.forward_hidden(
            input_ids,
            attention_allow_mask=attention_allow_mask,
            past_kvs=past_kvs,
            use_cache=use_cache,
        )
        return self.embedder.project_logits(hidden), next_kvs

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        ntp_labels: torch.Tensor,
        mtp_labels: torch.Tensor | None = None,
        *,
        attention_allow_mask: torch.Tensor | None = None,
        mtp_weight: float = 0.2,
        chunk_tokens: int = 4096,
        ntp_ref_nll: torch.Tensor | None = None,
        mtp_ref_nll: torch.Tensor | None = None,
        ntp_weight_floor: torch.Tensor | None = None,
        mtp_weight_floor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        hidden, _ = self.forward_hidden(input_ids, attention_allow_mask=attention_allow_mask)
        return checkpointed_mtp_ce_loss(
            hidden,
            self.embedder,
            self.mtp_heads,
            ntp_labels,
            mtp_labels,
            mtp_weight=mtp_weight,
            chunk_tokens=chunk_tokens,
            use_checkpoint=self.training,
            ntp_ref_nll=ntp_ref_nll,
            mtp_ref_nll=mtp_ref_nll,
            ntp_weight_floor=ntp_weight_floor,
            mtp_weight_floor=mtp_weight_floor,
        )
