"""Tests for HybridMuonAdamW partitioning, WSDSchedule, CooldownEMA, and end-to-end training loop."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dev_slm.config import DenseBaselineConfig, RecursiveSlmConfig
from dev_slm.data import DevelopmentalCollator, MemmapShardDataset, ShardWriter
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.train import CautiousAdamW, CooldownEMA, HybridMuonAdamW, NorMuon, TrainConfig, WSDSchedule, train_loop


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


def test_train_loop_wsd_three_stage_curriculum_and_resume(tmp_path: Path) -> None:
    def _make_const_ds(name: str, token_val: int) -> MemmapShardDataset:
        w = ShardWriter(tmp_path / name, split="train", max_tokens_per_shard=10_000)
        w.add_tokens([token_val] * 600)
        return MemmapShardDataset(w.finalize(), window_len=65)

    ds_a = _make_const_ds("phase_a", 20)
    ds_b = _make_const_ds("phase_b", 30)
    ds_c = _make_const_ds("phase_c", 40)

    seen_tokens_per_call: list[int] = []

    class _SpyCollator(DevelopmentalCollator):
        def collate_batch(self, raw_windows, **kwargs):
            vals = {int(w[0]) for w in raw_windows}
            assert len(vals) == 1
            seen_tokens_per_call.append(next(iter(vals)))
            return super().collate_batch(raw_windows, **kwargs)

    collator = _SpyCollator(seq_len=64, reg_ids=(3, 4, 5, 6), mtp_k=4, prefix_lm_prob=0.0, fim_prob=0.0, seed=42)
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
        arch="m1",
        tier="tiny",
        seq_len=64,
        batch_size=2,
        grad_accum_steps=1,
        total_steps=10,
        warmup_steps=1,
        decay_steps=2,
        phase_a_frac=0.20,
        r_train_min=2,
        r_train_max=2,
        ce_chunk_tokens=32,
        use_amp_bf16=False,
        async_mem_prefetch=True,
        log_every=1,
        save_every=4,
    )
    out_dir = tmp_path / "run_wsd"
    summary = train_loop(
        model,
        ds_b,
        collator,
        cfg,
        phase_a_dataset=ds_a,
        anneal_dataset=ds_c,
        device="cpu",
        out_dir=out_dir,
    )
    assert summary["curriculum_phases"] == {"phase_a_end_step": 2, "anneal_start_step": 8}
    assert seen_tokens_per_call == [20, 20, 30, 30, 30, 30, 30, 30, 40, 40]
    phase_ids = [rec["phase_id"] for rec in summary["history"]]
    assert phase_ids == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0]

    # Verify resume from checkpoint_latest.pt (saved at step 8) continues cleanly in Phase C.
    assert (out_dir / "checkpoint_latest.pt").exists()
    seen_tokens_per_call.clear()
    resume_cfg = TrainConfig(
        arch="m1",
        tier="tiny",
        seq_len=64,
        batch_size=2,
        grad_accum_steps=1,
        total_steps=10,
        warmup_steps=1,
        decay_steps=2,
        phase_a_frac=0.20,
        r_train_min=2,
        r_train_max=2,
        ce_chunk_tokens=32,
        use_amp_bf16=False,
        async_mem_prefetch=True,
        log_every=1,
        save_every=4,
        resume=True,
    )
    resumed_summary = train_loop(
        model,
        ds_b,
        collator,
        resume_cfg,
        phase_a_dataset=ds_a,
        anneal_dataset=ds_c,
        device="cpu",
        out_dir=out_dir,
    )
    assert resumed_summary["status"] == "completed"
    assert seen_tokens_per_call == [40, 40]


def test_trainer_cli_curriculum_auto_discovery_and_tokenizer_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import dev_slm.train.trainer as trainer_mod
    from dev_slm.data import prepare_corpus_shards, prepare_wsd_curriculum_shards

    base_docs = [
        "Once upon a time a friendly otter built a sturdy raft along the sunny riverbank.",
        "Every bright morning the little sparrow sang cheerful notes near the old oak tree.",
        "Mountains gather cool mist while streams carry fresh rainwater toward the wide valley.",
    ] * 80

    def _stream_factory(_stage_name: str, _stage_seed: int, preset: dict[str, float]):
        return [("local_story", iter(base_docs), max(0.1, 1.0 - preset["procedural_ratio"]))]

    curr_dir = tmp_path / "curr_shards"
    prepare_wsd_curriculum_shards(
        stream_factory=_stream_factory,
        out_dir=curr_dir,
        target_tokens=25_000,
        vocab_size=512,
        val_ratio=0.10,
        seed=11,
    )

    # Swap in a tiny RecursiveSLM so CLI integration test stays fast on CPU.
    def _tiny_model(arch: str, tier: str, *, use_null_mem_bias=False, use_reg_jepa=False, vocab_size=None):
        return RecursiveSLM(
            RecursiveSlmConfig(
                tier="tiny",
                d_model=64,
                d_emb=16,
                d_ff=128,
                n_q_heads=2,
                n_kv_heads=1,
                lora_rank=4,
                head_dim=32,
                vocab_size=vocab_size or 512,
                max_seq_len=1024,
            )
        )

    monkeypatch.setattr(trainer_mod, "build_model_from_tier", _tiny_model)

    out_dir = tmp_path / "cli_run"
    rc = trainer_mod.main(
        [
            "--shards-dir",
            str(curr_dir),
            "--out-dir",
            str(out_dir),
            "--arch",
            "m1",
            "--tier",
            "2M",
            "--total-steps",
            "5",
            "--warmup-steps",
            "1",
            "--decay-steps",
            "1",
            "--batch-size",
            "1",
            "--grad-accum-steps",
            "1",
            "--log-every",
            "1",
            "--save-every",
            "0",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["curriculum_phases"] == {"phase_a_end_step": 1, "anneal_start_step": 4}
    assert [r["phase_id"] for r in summary["history"]] == [0.0, 1.0, 1.0, 1.0, 2.0]

    # Build an incompatible anneal dir with a different vocab_size and confirm fail-fast guard.
    bad_anneal = tmp_path / "bad_anneal"
    prepare_corpus_shards(
        weighted_streams=[("local_story", iter(base_docs), 1.0)],
        out_dir=bad_anneal,
        target_tokens=6_000,
        vocab_size=600,
        procedural_ratio=0.0,
        val_ratio=0.10,
        seed=19,
    )
    with pytest.raises(ValueError, match="vocab_size mismatch"):
        trainer_mod.main(
            [
                "--shards-dir",
                str(curr_dir / "phase_b"),
                "--anneal-shards-dir",
                str(bad_anneal),
                "--out-dir",
                str(tmp_path / "bad_run"),
                "--arch",
                "m1",
                "--tier",
                "2M",
                "--total-steps",
                "2",
                "--batch-size",
                "1",
                "--grad-accum-steps",
                "1",
            ]
        )


def test_normuon_and_cautious_wd_behavior_and_legacy_parity() -> None:
    # 1. Verify NorMuon(use_normuon=False, use_cautious_wd=False) matches native torch.optim.Muon.
    torch.manual_seed(0)
    w_ref = torch.nn.Parameter(torch.randn(8, 12))
    w_cmp = torch.nn.Parameter(w_ref.detach().clone())
    opt_ref = torch.optim.Muon([w_ref], lr=0.02, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw")
    opt_cmp = NorMuon(
        [w_cmp],
        lr=0.02,
        weight_decay=0.1,
        momentum=0.95,
        adjust_lr_fn="match_rms_adamw",
        use_normuon=False,
        use_cautious_wd=False,
    )
    for _ in range(3):
        g = torch.randn_like(w_ref)
        w_ref.grad = g.clone()
        w_cmp.grad = g.clone()
        opt_ref.step()
        opt_cmp.step()
    assert torch.allclose(w_ref, w_cmp, atol=1e-6)

    # 2. Verify CautiousAdamW(use_cautious_wd=False) matches native torch.optim.AdamW.
    v_ref = torch.nn.Parameter(torch.randn(16))
    v_cmp = torch.nn.Parameter(v_ref.detach().clone())
    a_ref = torch.optim.AdamW([v_ref], lr=0.02, betas=(0.9, 0.95), weight_decay=0.1)
    a_cmp = CautiousAdamW([v_cmp], lr=0.02, betas=(0.9, 0.95), weight_decay=0.1, use_cautious_wd=False)
    for _ in range(3):
        g = torch.randn_like(v_ref)
        v_ref.grad = g.clone()
        v_cmp.grad = g.clone()
        a_ref.step()
        a_cmp.step()
    assert torch.allclose(v_ref, v_cmp, atol=1e-6)

    # 3. Verify Cautious Weight Decay applies decay strictly on coordinates where (update * param) > 0.
    p_cwd = torch.nn.Parameter(torch.tensor([2.0, 2.0]))
    p_nowd = torch.nn.Parameter(torch.tensor([2.0, 2.0]))
    opt_cwd = CautiousAdamW([p_cwd], lr=0.1, betas=(0.0, 0.0), weight_decay=0.5, use_cautious_wd=True)
    opt_nowd = CautiousAdamW([p_nowd], lr=0.1, betas=(0.0, 0.0), weight_decay=0.0, use_cautious_wd=False)
    # Coord 0: grad > 0 -> update > 0 == sign(param) -> CWD decays coord 0.
    # Coord 1: grad < 0 -> update < 0 != sign(param) -> CWD skips decay on coord 1 (matches wd=0).
    p_cwd.grad = torch.tensor([1.0, -1.0])
    p_nowd.grad = torch.tensor([1.0, -1.0])
    opt_cwd.step()
    opt_nowd.step()
    assert p_cwd[0].item() < p_nowd[0].item()
    assert p_cwd[1].item() == pytest.approx(p_nowd[1].item(), abs=1e-7)

    # 4. Verify NorMuon balances skewed row gradient energy across neurons while preserving update Frobenius scale.
    w_skew = torch.nn.Parameter(torch.zeros(6, 8))
    opt_nm = NorMuon([w_skew], lr=0.05, weight_decay=0.0, use_normuon=True, use_cautious_wd=False)
    skew_grad = torch.ones(6, 8)
    skew_grad[0] *= 100.0
    for _ in range(4):
        w_skew.grad = skew_grad.clone()
        opt_nm.step()
    row_norms = w_skew.detach().norm(dim=-1)
    assert row_norms.max().item() / max(1e-8, row_norms.min().item()) < 1.5


def test_hybrid_normuon_cwd_state_dict_resume_and_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = RecursiveSlmConfig(
        tier="tiny_optim_resume",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=128,
        max_seq_len=64,
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
    )
    torch.manual_seed(123)
    m_full = RecursiveSLM(cfg)
    init_sd = {k: v.clone() for k, v in m_full.state_dict().items()}
    opt_full = HybridMuonAdamW(m_full, lr=1e-3, weight_decay=0.1, use_normuon=True, use_cautious_wd=True)

    m_res = RecursiveSLM(cfg)
    m_res.load_state_dict(init_sd)
    opt_res = HybridMuonAdamW(m_res, lr=1e-3, weight_decay=0.1, use_normuon=True, use_cautious_wd=True)

    batches = [torch.randint(0, 128, (2, 16)) for _ in range(6)]
    for step_idx, inp in enumerate(batches):
        loss_f, _ = m_full.compute_loss(inp, inp, num_loops=4, checkpoint_loops=False)
        opt_full.zero_grad()
        loss_f.backward()
        opt_full.step()

        if step_idx == 3:
            saved_model = {k: v.clone() for k, v in m_res.state_dict().items()}
            saved_optim = opt_res.state_dict()
            m_res = RecursiveSLM(cfg)
            m_res.load_state_dict(saved_model)
            opt_res = HybridMuonAdamW(m_res, lr=1e-3, weight_decay=0.1, use_normuon=True, use_cautious_wd=True)
            opt_res.load_state_dict(saved_optim)

        loss_r, _ = m_res.compute_loss(inp, inp, num_loops=4, checkpoint_loops=False)
        opt_res.zero_grad()
        loss_r.backward()
        opt_res.step()

    for (k, pf), (_, pr) in zip(m_full.state_dict().items(), m_res.state_dict().items(), strict=True):
        assert torch.allclose(pf, pr, atol=1e-6), f"Resume mismatch on {k}"

    # Verify CLI flags --no-use-normuon / --no-use-cautious-wd wire through to TrainConfig.
    import json

    import dev_slm.train.trainer as trainer_mod
    from dev_slm.data import prepare_corpus_shards

    docs = ["Once upon a time a friendly otter built a sturdy raft along the riverbank."] * 80
    shards_dir = tmp_path / "shards"
    prepare_corpus_shards(
        weighted_streams=[("local_story", iter(docs), 1.0)],
        out_dir=shards_dir,
        target_tokens=6_000,
        vocab_size=512,
        procedural_ratio=0.0,
        val_ratio=0.10,
        seed=5,
    )

    def _tiny_model(arch: str, tier: str, *, use_null_mem_bias=False, use_reg_jepa=False, vocab_size=None):
        return RecursiveSLM(
            RecursiveSlmConfig(
                tier="tiny",
                d_model=64,
                d_emb=16,
                d_ff=128,
                n_q_heads=2,
                n_kv_heads=1,
                lora_rank=4,
                head_dim=32,
                vocab_size=vocab_size or 512,
                max_seq_len=1024,
                use_gated_attention=True,
                use_canon_layers=True,
                use_loop_attn_res=True,
            )
        )

    monkeypatch.setattr(trainer_mod, "build_model_from_tier", _tiny_model)

    out_dir = tmp_path / "cli_optim"
    rc = trainer_mod.main(
        [
            "--shards-dir",
            str(shards_dir),
            "--out-dir",
            str(out_dir),
            "--arch",
            "m1",
            "--tier",
            "2M",
            "--total-steps",
            "2",
            "--warmup-steps",
            "1",
            "--decay-steps",
            "1",
            "--batch-size",
            "1",
            "--grad-accum-steps",
            "1",
            "--no-use-normuon",
            "--no-use-cautious-wd",
            "--save-every",
            "0",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["use_normuon"] is False
    assert summary["config"]["use_cautious_wd"] is False


def test_trainer_null_mem_bias_clamp_init_from_checkpoint_and_mem_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import dev_slm.train.trainer as trainer_mod
    from dev_slm.data import prepare_corpus_shards
    from dev_slm.memory import TokenIdEpisodicStore
    from dev_slm.tokenizer import DevelopmentalTokenizer

    docs = [
        "Clara walked beside the bright meadow and met a quiet otter.",
        "Bram placed a copper lantern inside the stone mill at dusk.",
    ] * 60
    shards_dir = tmp_path / "shards"
    prepare_corpus_shards(
        weighted_streams=[("story", iter(docs), 1.0)],
        out_dir=shards_dir,
        target_tokens=6_000,
        vocab_size=512,
        procedural_ratio=0.0,
        val_ratio=0.10,
        seed=23,
    )
    tok = DevelopmentalTokenizer.load(shards_dir / "tokenizer.json")
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=16)
    store.ingest_texts(["Clara met a quiet otter.", "Bram placed a copper lantern inside the mill."], tok)
    store_dir = tmp_path / "store"
    store.save(store_dir)

    tiny_cfg = RecursiveSlmConfig(
        tier="tiny_stage2",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=tok.vocab_size,
        max_seq_len=1024,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
    )

    # Save a Stage-1 checkpoint with runaway null_mem_bias = +3.31.
    stage1_model = RecursiveSLM(tiny_cfg)
    with torch.no_grad():
        assert stage1_model.null_mem_bias is not None
        stage1_model.null_mem_bias.fill_(3.31)
    init_ckpt = tmp_path / "stage1_final.pt"
    torch.save(
        {
            "arch": "m3",
            "tier": "tiny_stage2",
            "model_cfg": tiny_cfg.__dict__,
            "model_state_dict": stage1_model.state_dict(),
        },
        init_ckpt,
    )

    monkeypatch.setattr(
        trainer_mod,
        "build_model_from_tier",
        lambda *_args, **_kwargs: RecursiveSLM(tiny_cfg),
    )

    out_dir = tmp_path / "stage2_run"
    rc = trainer_mod.main(
        [
            "--shards-dir",
            str(shards_dir),
            "--store-dir",
            str(store_dir),
            "--out-dir",
            str(out_dir),
            "--arch",
            "m3",
            "--tier",
            "10M",
            "--init-from-checkpoint",
            str(init_ckpt),
            "--reset-null-mem-bias",
            "--null-mem-bias-min",
            "-2.5",
            "--null-mem-bias-max",
            "1.5",
            "--mem-warmup-frac",
            "0.0",
            "--mem-dropout",
            "0.0",
            "--mem-copy-prob",
            "1.0",
            "--sleep-replay-prob",
            "0.0",
            "--total-steps",
            "3",
            "--warmup-steps",
            "1",
            "--decay-steps",
            "1",
            "--batch-size",
            "2",
            "--grad-accum-steps",
            "1",
            "--log-every",
            "1",
            "--save-every",
            "2",
            "--seed",
            "7",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["null_mem_bias"] is not None
    assert -2.5 <= summary["null_mem_bias"] <= 1.5
    assert summary["config"]["reset_null_mem_bias"] is True
    assert summary["config"]["mem_copy_prob"] == 1.0

    # Also test resume guard: resuming from checkpoint_latest.pt must NOT reset null_mem_bias back to 0.5.
    latest = torch.load(out_dir / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    latest["model_state_dict"]["null_mem_bias"] = torch.tensor(-1.25)
    torch.save(latest, out_dir / "checkpoint_latest.pt")

    rc2 = trainer_mod.main(
        [
            "--shards-dir",
            str(shards_dir),
            "--store-dir",
            str(store_dir),
            "--out-dir",
            str(out_dir),
            "--arch",
            "m3",
            "--tier",
            "10M",
            "--init-from-checkpoint",
            str(init_ckpt),
            "--reset-null-mem-bias",
            "--total-steps",
            "3",
            "--warmup-steps",
            "1",
            "--decay-steps",
            "1",
            "--batch-size",
            "2",
            "--grad-accum-steps",
            "1",
            "--log-every",
            "1",
            "--save-every",
            "2",
            "--resume",
            "--seed",
            "7",
        ]
    )
    assert rc2 == 0
    resumed_final = torch.load(out_dir / "checkpoint_final.pt", map_location="cpu", weights_only=False)
    assert float(resumed_final["model_state_dict"]["null_mem_bias"].item()) < -0.5

