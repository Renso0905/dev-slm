"""Locked v1.2 architecture configurations and exact parameter accounting (2M / 5M / 10M)."""

from __future__ import annotations

from dataclasses import dataclass

VOCAB_SIZE = 4096
HEAD_DIM = 64
MAX_SEQ_LEN = 1024
MEM_CHUNK_SIZE = 64
MEM_KEY_DIM = 128
NUM_REGISTER_SLOTS = 4
MTP_AUX_HEADS = 3


@dataclass(frozen=True)
class RecursiveSlmConfig:
    """Locked configuration for one M1/M2 recursive SLM tier (Prelude -> Core x R -> Coda)."""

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

    def validate(self) -> None:
        if self.n_q_heads * self.head_dim != self.d_model:
            raise ValueError(f"{self.tier}: n_q_heads * head_dim must equal d_model")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(f"{self.tier}: n_q_heads must be divisible by n_kv_heads")
        if self.d_ff % 64 != 0:
            raise ValueError(f"{self.tier}: d_ff must be a multiple of 64")
        if self.d_emb * 4 != self.d_model:
            raise ValueError(f"{self.tier}: d_emb / d_model must stay constant at 0.25")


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


def _single_block_params(d_model: int, d_ff: int, n_q: int, n_kv: int, head_dim: int) -> int:
    attn = d_model * (n_q * head_dim) + 2 * d_model * (n_kv * head_dim) + (n_q * head_dim) * d_model
    ffn = 3 * d_model * d_ff
    norms = 2 * d_model + 2 * head_dim  # 2x Pre-Norm RMSNorm(d_model) + QK-Norm(head_dim)
    return attn + ffn + norms


def estimate_recursive_params(cfg: RecursiveSlmConfig) -> dict[str, int]:
    """Return exact inference and train-only MTP parameter breakdown for a RecursiveSlmConfig."""
    cfg.validate()
    d = cfg.d_model
    dh = cfg.head_dim
    one_block = _single_block_params(d, cfg.d_ff, cfg.n_q_heads, cfg.n_kv_heads, dh)
    blocks_and_final_norm = 3 * one_block + d

    tied_emb = cfg.vocab_size * cfg.d_emb + cfg.d_emb * d + d + 1  # E + P + RMSNorm_emb + logit_gain
    r = cfg.lora_rank
    entry_lora = (
        r * (d + cfg.n_q_heads * dh)
        + 2 * r * (d + cfg.n_kv_heads * dh)
        + r * (cfg.n_q_heads * dh + d)
        + 2 * r * (d + cfg.d_ff)
        + r * (cfg.d_ff + d)
    )
    gates = cfg.n_kv_heads + d  # per-KV-head alpha + per-channel beta
    episodic = (2 * d * cfg.mem_key_dim + d + cfg.n_kv_heads * dh + 1) if cfg.use_episodic_memory else 0

    inference_total = blocks_and_final_norm + tied_emb + entry_lora + gates + episodic
    mtp_train_only = cfg.mtp_aux_heads * d * cfg.d_emb
    return {
        "blocks_and_final_norm": blocks_and_final_norm,
        "tied_emb": tied_emb,
        "entry_lora": entry_lora,
        "gates": gates,
        "episodic": episodic,
        "inference_total": inference_total,
        "mtp_train_only": mtp_train_only,
        "train_total": inference_total + mtp_train_only,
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

DENSE_BASELINES: dict[str, DenseBaselineConfig] = {
    "M0-2M": DenseBaselineConfig(tier="M0-2M", n_layers=6, d_model=192, d_emb=64, d_ff=320, n_q_heads=3, n_kv_heads=1),
    "M0-5M": DenseBaselineConfig(tier="M0-5M", n_layers=8, d_model=256, d_emb=96, d_ff=480, n_q_heads=4, n_kv_heads=2),
    "M0-10M": DenseBaselineConfig(
        tier="M0-10M", n_layers=8, d_model=384, d_emb=128, d_ff=640, n_q_heads=6, n_kv_heads=2
    ),
}
