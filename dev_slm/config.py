"""Locked v1.2/v1.3 architecture configurations and exact parameter accounting (2M / 5M / 10M)."""

from __future__ import annotations

from dataclasses import dataclass, replace

VOCAB_SIZE = 4096
HEAD_DIM = 64
MAX_SEQ_LEN = 1024
MEM_CHUNK_SIZE = 64
MEM_KEY_DIM = 128
NUM_REGISTER_SLOTS = 4
MTP_AUX_HEADS = 3
POINTER_RANK = 16

# M11 group counts, ordered by activation index. Each row spans exactly 1,408 channels.
SCN_LAYOUTS = {
    0: (1408, 0, 0, 0),
    25: (1056, 60, 30, 14),
    50: (704, 120, 58, 29),
    75: (352, 176, 88, 44),
    100: (0, 236, 118, 58),
}
# Same capacity fractions in the 320-channel, 8K-vocabulary scratch experiment.
SCN_SMALL_LAYOUTS = {
    0: (320, 0, 0, 0),
    25: (240, 16, 6, 3),
    50: (160, 28, 14, 6),
    75: (80, 40, 20, 10),
    100: (0, 56, 26, 13),
}
SCN_MODES = ("dynamic", "static", "quad", "dense")
SCN_RANK = 16
READ_RANK = 32
READ_MODES = ("off", "additive", "cooperative", "scalar", "noise")


def scn_layout(percent: int, mode: str = "dynamic", d_ff: int = 1408) -> tuple[int, int, int, int]:
    if percent not in SCN_LAYOUTS or mode not in SCN_MODES or (percent == 0 and mode != "dynamic"):
        raise ValueError("Invalid SCN capacity or control")
    if not percent:
        return d_ff, 0, 0, 0
    if d_ff == 256 and (percent, mode) == (100, "dynamic"):
        return 0, 48, 20, 10
    if d_ff not in (320, 1408):
        raise ValueError("M11 supports feedforward widths 320 and 1408")
    singles, duals, quads, octos = (SCN_SMALL_LAYOUTS if d_ff == 320 else SCN_LAYOUTS)[percent]
    if mode == "quad":
        return singles, 0, (d_ff - singles) // 4, 0
    return singles, duals, quads, octos


def scn_params(d_model: int, percent: int, mode: str, d_ff: int = 1408) -> int:
    _, duals, quads, octos = scn_layout(percent, mode, d_ff)
    edges = duals + 6 * quads + 28 * octos
    groups = duals + quads + octos
    return SCN_RANK * (2 * d_model + groups) + (SCN_RANK + 2) * edges if percent else 0


@dataclass(frozen=True)
class RecursiveSlmConfig:
    """Locked configuration for one M1/M2/M3 recursive SLM tier (Prelude -> Core x R -> Coda)."""

    tier: str
    d_model: int
    d_emb: int
    d_ff: int
    n_q_heads: int
    n_kv_heads: int
    lora_rank: int
    head_dim: int = HEAD_DIM
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    mem_chunk_size: int = MEM_CHUNK_SIZE
    mem_key_dim: int = MEM_KEY_DIM
    num_register_slots: int = NUM_REGISTER_SLOTS
    mtp_aux_heads: int = MTP_AUX_HEADS
    r_train_min: int = 2
    r_train_max: int = 8
    r_eval_min: int = 3
    r_eval_max: int = 12
    use_episodic_memory: bool = True
    # Optional v1.3 sample-efficiency & M3 architectural upgrades (all default off for M1/M2 compat).
    use_null_mem_bias: bool = False
    use_reg_jepa: bool = False
    rope_fraction: float = 1.0
    relational_kv_heads: int = 0
    relational_num_symbols: int = 32
    use_context_gated_lora: bool = False
    # Optional 2025-2026 Tier-1 upgrades (default off for backward compat; enabled on M3-10M-V8K).
    use_gated_attention: bool = False
    use_canon_layers: bool = False
    canon_kernel_size: int = 4
    use_loop_attn_res: bool = False
    loop_attn_res_window: int = 4
    # Checkpointed inference policy. Old checkpoints keep their original reader.
    memory_policy: str = "legacy"
    memory_calls: int = 4
    # Optional M10-WM iterative working-memory refiner over retrieved tokens (default off).
    wm_rounds: int = 0
    wm_dim: int = 64
    wm_heads: int = 4
    wm_ff_dim: int = 96
    wm_exchange: bool = True
    scn_percent: int = 0
    scn_mode: str = "dynamic"
    read_mode: str = "off"
    unified: bool = False  # Full Prelude, loop identity and three-output Coda, together.

    def validate(self) -> None:
        if self.memory_policy not in ("legacy", "m4_m7") or not 1 <= self.memory_calls <= 6:
            raise ValueError("Unsupported memory policy or call budget")
        if self.memory_policy == "m4_m7" and not self.use_episodic_memory:
            raise ValueError("Integrated memory requires episodic attention")
        scn_layout(self.scn_percent, self.scn_mode, self.d_ff)
        if self.read_mode not in READ_MODES:
            raise ValueError("Unsupported M12 read mode")
        if self.unified:
            if not (self.use_episodic_memory and self.use_canon_layers and self.use_loop_attn_res
                    and self.r_train_max >= 2 and self.wm_rounds and self.scn_percent == 100
                    and self.scn_mode == "dynamic" and self.read_mode == "additive"):
                raise ValueError("Unified model requires Canon, depth attention, WM, pairwise and additive reads")
        elif self.read_mode != "off" and (not self.use_episodic_memory or self.wm_rounds or self.scn_percent):
            raise ValueError("M12 requires episodic memory with M10-WM and M11 disabled")
        if not self.unified and self.scn_percent and self.wm_rounds:
            raise ValueError("M11 requires M10-WM off")
        if self.wm_rounds < 0:
            raise ValueError(f"{self.tier}: wm_rounds must be >= 0, got {self.wm_rounds}")
        if self.wm_rounds > 0:
            if not self.use_episodic_memory:
                raise ValueError(f"{self.tier}: wm_rounds > 0 requires use_episodic_memory=True")
            if self.wm_dim <= 0 or self.wm_heads <= 0 or self.wm_dim % self.wm_heads != 0 or self.wm_ff_dim <= 0:
                raise ValueError(f"{self.tier}: invalid wm_dim/wm_heads/wm_ff_dim")
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError(f"{self.tier}: n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(f"{self.tier}: n_q_heads must be divisible by n_kv_heads")
        if self.d_ff % 64 != 0:
            raise ValueError(f"{self.tier}: d_ff must be a multiple of 64")
        if self.d_emb * 4 != self.d_model:
            raise ValueError(f"{self.tier}: d_emb / d_model must stay constant at 0.25")
        if not (0.0 < self.rope_fraction <= 1.0):
            raise ValueError(f"{self.tier}: rope_fraction must lie in (0, 1], got {self.rope_fraction}")
        rotary_dim = int(round(self.head_dim * self.rope_fraction))
        if rotary_dim < 2 or rotary_dim > self.head_dim or (rotary_dim % 2 != 0):
            raise ValueError(
                f"{self.tier}: rotary_dim={rotary_dim} (head_dim={self.head_dim}, rope_fraction={self.rope_fraction}) "
                "must be an even integer in [2, head_dim]"
            )
        if not (0 <= self.relational_kv_heads < self.n_kv_heads):
            raise ValueError(
                f"{self.tier}: relational_kv_heads ({self.relational_kv_heads}) "
                f"must satisfy 0 <= rel < n_kv_heads ({self.n_kv_heads})"
            )
        if self.relational_kv_heads > 0 and self.relational_num_symbols < 2:
            raise ValueError(f"{self.tier}: relational_num_symbols must be >= 2 when relational_kv_heads > 0")
        if self.use_context_gated_lora and self.lora_rank <= 0:
            raise ValueError(f"{self.tier}: use_context_gated_lora requires lora_rank > 0")
        if self.use_canon_layers and self.canon_kernel_size < 1:
            raise ValueError(f"{self.tier}: canon_kernel_size must be >= 1, got {self.canon_kernel_size}")
        if self.use_loop_attn_res and self.loop_attn_res_window < 1:
            raise ValueError(f"{self.tier}: loop_attn_res_window must be >= 1, got {self.loop_attn_res_window}")


@dataclass(frozen=True)
class DenseBaselineConfig:
    """Locked configuration for one iso-parameter M0 dense Transformer baseline."""

    tier: str
    n_layers: int
    d_model: int
    d_emb: int
    d_ff: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int = HEAD_DIM
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    num_register_slots: int = NUM_REGISTER_SLOTS
    mtp_aux_heads: int = MTP_AUX_HEADS

    def validate(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError(f"{self.tier}: n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(f"{self.tier}: n_q_heads must be divisible by n_kv_heads")


def _single_block_params(
    d_model: int,
    d_ff: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
    *,
    use_gated_attention: bool = False,
    use_canon_layers: bool = False,
    canon_kernel_size: int = 4,
) -> int:
    attn = d_model * (n_q * head_dim) + 2 * d_model * (n_kv * head_dim) + (n_q * head_dim) * d_model
    if use_gated_attention:
        attn += d_model * n_q  # G1 headwise sigmoid gate (w_attn_gate)
    ffn = 3 * d_model * d_ff
    norms = 2 * d_model + 2 * head_dim  # 2x Pre-Norm RMSNorm(d_model) + QK-Norm(head_dim)
    canon = (2 * d_model * canon_kernel_size) if use_canon_layers else 0  # Canon-A + Canon-C depthwise conv
    return attn + ffn + norms + canon


def estimate_recursive_params(cfg: RecursiveSlmConfig) -> dict[str, int]:
    """Return exact inference and train-only parameter breakdown for a RecursiveSlmConfig."""
    cfg.validate()
    d = cfg.d_model
    dh = cfg.head_dim
    rel_kv = cfg.relational_kv_heads
    n_sensory_kv = cfg.n_kv_heads - rel_kv

    one_block = _single_block_params(
        d,
        cfg.d_ff,
        cfg.n_q_heads,
        cfg.n_kv_heads,
        dh,
        use_gated_attention=cfg.use_gated_attention,
        use_canon_layers=cfg.use_canon_layers,
        canon_kernel_size=cfg.canon_kernel_size,
    )
    core_rel_delta = (
        rel_kv * (d * cfg.relational_num_symbols + cfg.relational_num_symbols * dh) - rel_kv * d * dh
        if rel_kv > 0
        else 0
    )
    blocks_and_final_norm = 3 * one_block + core_rel_delta + d

    tied_emb = cfg.vocab_size * cfg.d_emb + cfg.d_emb * d + d + 1  # E + P + RMSNorm_emb + logit_gain
    r = cfg.lora_rank
    entry_lora = (
        r * (d + cfg.n_q_heads * dh)
        + r * (d + cfg.n_kv_heads * dh)  # wk
        + r * (d + n_sensory_kv * dh)  # wv (sensory KV heads only)
        + r * (cfg.n_q_heads * dh + d)
        + 2 * r * (d + cfg.d_ff)
        + r * (cfg.d_ff + d)
    )
    if cfg.use_context_gated_lora:
        entry_lora += d * r  # w_ctx_gate

    # Per-sensory-KV-head alpha + either Loop-AttnRes (w_depth_q + depth_norm) or static g_beta.
    gates = n_sensory_kv + (2 * d if cfg.use_loop_attn_res else d)
    episodic = (
        (2 * d * cfg.mem_key_dim + d + cfg.n_kv_heads * dh + 1 + (1 if cfg.use_null_mem_bias else 0))
        if cfg.use_episodic_memory
        else 0
    )

    wm_params = (
        (
            d
            + 3 * d * cfg.wm_dim
            + 3 * cfg.wm_dim
            + 4 * cfg.wm_dim * cfg.wm_dim
            + 2 * cfg.wm_dim * cfg.wm_ff_dim
            + 1
        )
        if cfg.wm_rounds > 0
        else 0
    )

    scn = scn_params(d, cfg.scn_percent, cfg.scn_mode, cfg.d_ff)
    # M13 scalar control matches the M12 count exactly: 2d*r + r*r + r*d. Noise has no weights.
    read = READ_RANK * (3 * d + READ_RANK) if cfg.read_mode not in ("off", "noise") else 0
    inference_total = blocks_and_final_norm + tied_emb + entry_lora + gates + episodic + wm_params + scn + read
    if cfg.unified:
        canon_bd = cfg.canon_kernel_size * (d + 2 * cfg.n_kv_heads * dh + 2 * cfg.d_ff)
        # Replace one depth query with R-1 queries, add R embeddings, R exit gates and one norm.
        loop_identity = (3 * cfg.r_train_max - 1) * d
        pointer = 4 * d * POINTER_RANK + 3 * d + 3
        inference_total += canon_bd + loop_identity + pointer
    mtp_train_only = cfg.mtp_aux_heads * d * cfg.d_emb
    jepa_train_only = (d * d) if cfg.use_reg_jepa else 0
    return {
        "blocks_and_final_norm": blocks_and_final_norm,
        "tied_emb": tied_emb,
        "entry_lora": entry_lora,
        "gates": gates,
        "episodic": episodic,
        "wm_params": wm_params,
        "scn_params": scn,
        "read_params": read,
        **({"canon_bd": canon_bd, "loop_identity": loop_identity, "pointer": pointer} if cfg.unified else {}),
        "inference_total": inference_total,
        "mtp_train_only": mtp_train_only,
        "jepa_train_only": jepa_train_only,
        "train_total": inference_total + mtp_train_only + jepa_train_only,
    }


def estimate_dense_params(cfg: DenseBaselineConfig) -> dict[str, int]:
    """Return exact inference and train-only MTP parameter breakdown for an M0 dense baseline."""
    cfg.validate()
    d = cfg.d_model
    one_block = _single_block_params(d, cfg.d_ff, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim)
    blocks_and_final_norm = cfg.n_layers * one_block + d
    tied_emb = cfg.vocab_size * cfg.d_emb + cfg.d_emb * d + d + 1
    inference_total = blocks_and_final_norm + tied_emb
    mtp_train_only = cfg.mtp_aux_heads * d * cfg.d_emb
    return {
        "blocks_and_final_norm": blocks_and_final_norm,
        "tied_emb": tied_emb,
        "inference_total": inference_total,
        "mtp_train_only": mtp_train_only,
        "train_total": inference_total + mtp_train_only,
    }


RECURSIVE_TIERS: dict[str, RecursiveSlmConfig] = {
    "2M": RecursiveSlmConfig(tier="2M", d_model=256, d_emb=64, d_ff=448, n_q_heads=4, n_kv_heads=2, lora_rank=8),
    "5M": RecursiveSlmConfig(tier="5M", d_model=384, d_emb=96, d_ff=896, n_q_heads=6, n_kv_heads=2, lora_rank=12),
    "10M": RecursiveSlmConfig(tier="10M", d_model=512, d_emb=128, d_ff=1472, n_q_heads=8, n_kv_heads=2, lora_rank=16),
}

# M3 tiers: M2 + learnable [NULL_MEM] bias + train-only <reg_0..2> JEPA + pRoPE (0.75)
# + 1 Role-Bottleneck Relational KV Head (M=32 symbols, V_0 excluded) + Context-Gated Diagonal LoRA.
# Strictly below the 5.0M (4.88M) and 10.0M (9.62M) locked inference ceilings.
RECURSIVE_M3_TIERS: dict[str, RecursiveSlmConfig] = {
    "M3-5M": RecursiveSlmConfig(
        tier="M3-5M",
        d_model=384,
        d_emb=96,
        d_ff=896,
        n_q_heads=6,
        n_kv_heads=2,
        lora_rank=12,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=32,
        use_context_gated_lora=True,
    ),
    "M3-10M": RecursiveSlmConfig(
        tier="M3-10M",
        d_model=512,
        d_emb=128,
        d_ff=1472,
        n_q_heads=8,
        n_kv_heads=2,
        lora_rank=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=32,
        use_context_gated_lora=True,
    ),
    # V=8192 M3-10M tier with 2025-2026 Tier-1 upgrades (G1 + Canon-A/C + Loop-AttnRes):
    # trims d_ff 1472->1408 so inference params stay strictly <10.0M (9.868M, emb 11.3%).
    "M3-10M-V8K": RecursiveSlmConfig(
        tier="M3-10M-V8K",
        d_model=512,
        d_emb=128,
        d_ff=1408,
        n_q_heads=8,
        n_kv_heads=2,
        lora_rank=16,
        vocab_size=8192,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=32,
        use_context_gated_lora=True,
        use_gated_attention=True,
        use_canon_layers=True,
        canon_kernel_size=4,
        use_loop_attn_res=True,
        loop_attn_res_window=4,
    ),
}

# One joint 2M tier. Narrow SwiGLU to retain all three memory mechanisms within budget.
RECURSIVE_M3_TIERS["M3-2M-UNIFIED"] = replace(
    RECURSIVE_M3_TIERS["M3-10M-V8K"],
    tier="M3-2M-UNIFIED",
    unified=True,
    d_model=256,
    d_emb=64,
    d_ff=256,
    n_q_heads=4,
    lora_rank=8,
    mem_chunk_size=128,
    memory_policy="m4_m7",
    wm_rounds=3,
    scn_percent=100,
    read_mode="additive",
)

DENSE_BASELINES: dict[str, DenseBaselineConfig] = {
    "M0-2M": DenseBaselineConfig(tier="M0-2M", n_layers=6, d_model=192, d_emb=64, d_ff=320, n_q_heads=3, n_kv_heads=1),
    "M0-5M": DenseBaselineConfig(tier="M0-5M", n_layers=8, d_model=256, d_emb=96, d_ff=480, n_q_heads=4, n_kv_heads=2),
    "M0-10M": DenseBaselineConfig(
        tier="M0-10M", n_layers=8, d_model=384, d_emb=128, d_ff=640, n_q_heads=6, n_kv_heads=2
    ),
}
