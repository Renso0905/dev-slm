"""Tests for HybridMuonAdamW partitioning, WSDSchedule, CooldownEMA, and end-to-end training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dev_slm.config import DenseBaselineConfig, RecursiveSlmConfig
from dev_slm.data import DevelopmentalCollator, MemmapShardDataset, ShardWriter
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.train import CooldownEMA, HybridMuonAdamW, TrainConfig, WSDSchedule, train_loop


def test_wsd_schedule_warmup_stable_decay_boundaries() -> None:
    sched = WSDSchedule(total_steps=100, warmup_steps=10, decay_steps=20, min_lr_ratio=0.1)
    assert sched.decay_start_step == 80
    assert sched.lr_multiplier(0) == pytest.approx(0.1)
    assert sched.lr_multiplier(9) == pytest.approx(1.0)
    assert sched.lr_multiplier(50) == pytest.approx(1.0)
    assert sched.lr_multiplier(80) == pytest.approx(1.0)
    assert sched.lr_multiplier(90) == pytest.approx(0.55)
    assert sched.lr_multiplier(100) == pytest.approx(0.1)


def test_hybrid_muon_adamw_partitions_every_parameter_disjointly() -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny", d_model=64, d_emb=16, d_ff=128, n_q_heads=2, n_kv_heads=1, lora_rank=4, head_dim=32, vocab_size=128
    )
    model = RecursiveSLM(cfg)
    muon_p, adamw_d, adamw_nd = model.parameter_groups_for_optim()

    all_ids = [id(p) for p in (*muon_p, *adamw_d, *adamw_nd)]
    assert len(all_ids) == len(set(all_ids)), "Duplicate parameter across optimizer groups!"
    assert set(all_ids) == {id(p) for p in model.parameters()}, "Missing parameter from optimizer groups!"
    assert all(p.ndim == 2 for p in muon_p)

    optim = HybridMuonAdamW(model, lr=1e-3, weight_decay=0.1)
    assert sum(optim.param_counts.values()) == sum(p.numel() for p in model.parameters())


def test_cooldown_ema_stays_dormant_before_decay_start() -> None:
    lin = torch.nn.Linear(4, 4, bias=False)
    ema = CooldownEMA(lin, start_step=5, decay=0.9)
    for step in range(5):
        ema.update(lin, step=step)
    assert ema.num_updates == 0
    assert not ema.shadow

    with torch.no_grad():
        lin.weight.fill_(2.0)
    ema.update(lin, step=5)
    assert ema.num_updates == 1
    with torch.no_grad():
        lin.weight.fill_(4.0)
    ema.update(lin, step=6)
    ema.apply_to(lin)
    assert torch.allclose(lin.weight, torch.full((4, 4), 3.0))


@pytest.mark.parametrize("arch", ["m0", "m1"])
def test_train_loop_runs_cleanly_on_cpu_and_saves_checkpoint(tmp_path: Path, arch: str) -> None:
    shard_dir = tmp_path / "shards"
    writer = ShardWriter(shard_dir, split="train", max_tokens_per_shard=10_000)
    writer.add_tokens([i % 120 + 7 for i in range(600)])
    shards = writer.finalize()
    ds = MemmapShardDataset(shards, window_len=65)

    collator = DevelopmentalCollator(seq_len=64, reg_ids=(3, 4, 5, 6), mtp_k=4, seed=42)
    if arch == "m0":
        model: DenseBaselineLM | RecursiveSLM = DenseBaselineLM(
            DenseBaselineConfig(
                tier="tiny",
                n_layers=2,
                d_model=64,
                d_emb=16,
                d_ff=128,
                n_q_heads=2,
                n_kv_heads=1,
                head_dim=32,
                vocab_size=128,
                max_seq_len=64,
            )
        )
    else:
        model = RecursiveSLM(
            RecursiveSlmConfig(
                tier="tiny",
                d_model=64,
                d_emb=16,
                d_ff=128,
                n_q_heads=2,
                n_kv_heads=1,
                lora_rank=4,
                head_dim=32,
                vocab_size=128,
                max_seq_len=64,
            )
        )

    cfg = TrainConfig(
        arch=arch,
        tier="tiny",
        seq_len=64,
        batch_size=2,
        total_steps=3,
        warmup_steps=1,
        decay_steps=1,
        r_train_min=2,
        r_train_max=3,
        ce_chunk_tokens=32,
        use_amp_bf16=False,
        log_every=1,
    )
    out_dir = tmp_path / f"run_{arch}"
    summary = train_loop(model, ds, collator, cfg, val_dataset=ds, device="cpu", out_dir=out_dir)
    assert summary["total_tokens_seen"] == 3 * 2 * 64
    assert summary["val_loss"] is not None
    assert (out_dir / "checkpoint_final.pt").exists()
    assert (out_dir / "train_summary.json").exists()
