"""Research-only Unified 6M dimensions. The archived backbone has no 384-wide cooperation layout."""

from dataclasses import asdict, replace
from itertools import combinations
from math import sqrt

import torch
from torch import nn

from dev_slm.config import RECURSIVE_M3_TIERS, SCN_RANK, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.model.cooperation import CooperativeBranch, _BranchLinear
from dev_slm.model.initialize import TIER
from dev_slm.model.layers import FastRMSNorm, RotaryEmbedding, TiedFactorizedEmbedding, TransformerBlock
from dev_slm.model.pointer import PointerCoda
from dev_slm.model.recursive import WorkingMemoryRefiner

from .architecture import DEFAULT, DirectionalRead, GuardedCore


class BalancedConfig(RecursiveSlmConfig):
    def backbone(self):
        # Base estimator covers all ordinary blocks, retrieval and working memory.
        return RecursiveSlmConfig(**{**asdict(self), "scn_percent": 0, "read_mode": "off", "unified": False})

    def validate(self):
        if self != replace(BALANCED_6M, tier=self.tier):
            raise ValueError("Unsupported variation of the 6M architecture")
        self.backbone().validate()


BALANCED_6M = BalancedConfig(
    **asdict(
        replace(
            RECURSIVE_M3_TIERS[TIER],
            tier="M3-6M-UNIFIED",
            d_model=512,
            d_emb=128,
            d_ff=384,
            n_q_heads=8,
            n_kv_heads=4,
            relational_kv_heads=2,
            relational_num_symbols=64,
            lora_rank=12,
            mem_key_dim=192,
            wm_dim=96,
            wm_heads=6,
            wm_ff_dim=144,
        )
    )
)


class BalancedCooperation(CooperativeBranch):
    """Give each interaction order exactly 128 channels. Reuse the standard gated forward."""

    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.mode = cfg.scn_mode
        self.layout = (0, 64, 32, 16)
        self.out = _BranchLinear(SCN_RANK, cfg.d_model, bias=False)
        nn.init.zeros_(self.out.weight)
        edges = []
        self.blocks = []
        start = 0
        for width, count in zip((2, 4, 8), self.layout[1:], strict=True):
            self.blocks.append((count, width * (width - 1) // 2))
            for _ in range(count):
                edges.extend(combinations(range(start, start + width), 2))
                start += width
        if start != cfg.d_ff:
            raise ValueError("Cooperation layout mismatch")
        self.register_buffer("indices", torch.tensor(edges, dtype=torch.long).T.contiguous(), persistent=False)
        self.context = _BranchLinear(cfg.d_model, SCN_RANK, bias=False)
        self.gate = _BranchLinear(SCN_RANK, len(edges))
        nn.init.constant_(self.gate.bias, -1.0)
        self.strength = nn.Parameter(torch.randn(len(edges)))
        self.joint = _BranchLinear(sum(self.layout), SCN_RANK, bias=False)


class BalancedCore(GuardedCore):
    def __init__(self, cfg, common):
        TransformerBlock.__init__(
            self,
            **common,
            lora_rank=cfg.lora_rank,
            relational_kv_heads=cfg.relational_kv_heads,
            relational_num_symbols=cfg.relational_num_symbols,
            use_context_gated_lora=cfg.use_context_gated_lora,
        )
        self.design = DEFAULT
        self.scn = BalancedCooperation(cfg)
        self.read_update = DirectionalRead(cfg.d_model, cfg.read_mode)


def initialize_balanced(model, cfg):
    """Assemble the same modules in Unified initialization order, with the wider cooperative Core."""
    cfg.validate()
    nn.Module.__init__(model)
    model.cfg = cfg
    d = cfg.d_model
    common = dict(
        d_model=d,
        d_ff=cfg.d_ff,
        n_q_heads=cfg.n_q_heads,
        n_kv_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        use_gated_attention=cfg.use_gated_attention,
        use_canon_layers=cfg.use_canon_layers,
        canon_kernel_size=cfg.canon_kernel_size,
    )
    model.embedder = TiedFactorizedEmbedding(cfg.vocab_size, cfg.d_emb, d)
    model.rope = RotaryEmbedding(cfg.head_dim, max_seq_len=cfg.max_seq_len, rope_fraction=cfg.rope_fraction)
    model.prelude = TransformerBlock(**common, full_canon=True, lora_rank=0)
    model.core = BalancedCore(cfg, common)
    model.coda = TransformerBlock(**common, lora_rank=0)
    model.pointer = PointerCoda(d)
    model.loop_norm = FastRMSNorm(d)
    model.loop_embedding = nn.Parameter(torch.zeros(cfg.r_train_max, d))
    model.exit_gate = nn.Parameter(torch.ones(cfg.r_train_max, d))
    model.g_alpha = nn.Parameter(torch.zeros(cfg.n_kv_heads - cfg.relational_kv_heads))
    model.g_beta = None
    model.w_depth_q = nn.Parameter(torch.zeros(cfg.r_train_max - 1, d))
    model.depth_norm = FastRMSNorm(d)
    model.w_q_mem = nn.Linear(d, cfg.mem_key_dim, bias=False)
    model.w_k_mem = nn.Linear(d, cfg.mem_key_dim, bias=False)
    for layer in (model.w_q_mem, model.w_k_mem):
        nn.init.normal_(layer.weight, std=1 / sqrt(d))
    model.mem_seg_emb = nn.Parameter(torch.zeros(d))
    model.k_null = nn.Parameter(torch.randn(cfg.n_kv_heads, cfg.head_dim) * (1 / sqrt(cfg.head_dim)))
    model.g_tau = nn.Parameter(torch.tensor(-0.4))
    model.null_mem_bias = nn.Parameter(torch.tensor(2.0))
    model.wm_refiner = WorkingMemoryRefiner(
        d,
        wm_dim=cfg.wm_dim,
        wm_heads=cfg.wm_heads,
        wm_ff_dim=cfg.wm_ff_dim,
        rounds=cfg.wm_rounds,
        exchange=cfg.wm_exchange,
    )
    model.final_norm = FastRMSNorm(d)
    model.mtp_heads = nn.ModuleList(nn.Linear(d, cfg.d_emb, bias=False) for _ in range(cfg.mtp_aux_heads))
    for head in model.mtp_heads:
        nn.init.normal_(head.weight, std=1 / sqrt(d))
    model.jepa_pred = nn.Linear(d, d, bias=False)
    nn.init.normal_(model.jepa_pred.weight, std=1 / sqrt(d))


def balanced_counts(model):
    cfg = model.cfg
    counts = estimate_recursive_params(cfg.backbone())
    d = cfg.d_model

    def num(module):
        return sum(p.numel() for p in module.parameters())

    additions = dict(
        scn_params=num(model.core.scn),
        read_params=num(model.core.read_update),
        canon_bd=num(model.prelude.canon_b) + num(model.prelude.canon_d),
        loop_identity=(3 * cfg.r_train_max - 1) * d,
        pointer=num(model.pointer),
    )
    counts.update(additions)
    for key in ("inference_total", "train_total"):
        counts[key] += sum(additions.values())
    return counts
