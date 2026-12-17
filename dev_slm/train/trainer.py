"""RTX 3080 (fp32 master + bf16 autocast) training loop for M0 Dense and M1/M2/M3 Recursive SLMs."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dev_slm.config import DENSE_BASELINES, RECURSIVE_M3_TIERS, RECURSIVE_TIERS
from dev_slm.data import (
    CollatedBatch,
    DevelopmentalCollator,
    MemmapRefNllDataset,
    MemmapShardDataset,
    build_token_freq_floor_table,
    resolve_ref_nll_paths,
)
from dev_slm.memory import (
    AsyncMemoryPrefetcher,
    EpisodicMemoryBatch,
    TokenIdEpisodicStore,
    build_memory_copy_batch,
    build_sleep_bridge_batch,
    build_training_memory_batch,
)
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule


@dataclass(frozen=True)
class TrainConfig:
    arch: str = "m1"  # "m0", "m1", "m2", or "m3"
    tier: str = "2M"  # "2M" / "5M" / "10M" (or "M0-2M", "M3-10M", etc.)
    seq_len: int = 1024
    batch_size: int = 32
    grad_accum_steps: int = 1
    total_steps: int = 1_000
    warmup_steps: int = 100
    decay_steps: int = 200
    lr: float = 1e-3
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    mtp_weight: float = 0.2
    prefix_lm_prob: float = 0.25
    fim_prob: float = 0.0
    prefix_sentence_shuffle_prob: float = 0.0
    ce_chunk_tokens: int = 4096
    r_train_min: int = 2
    r_train_max: int = 8
    # P4: Loop-wise deep supervision & Pre-Coda <reg_0..2> JEPA
    deep_supervision: bool = False
    deep_sup_weight: float = 0.30
    jepa_weight: float = 0.0
    fixed_point_weight: float = 0.0
    use_null_mem_bias: bool = False
    use_reg_jepa: bool = False
    # P1: M2/M3 Episodic Memory & Zero-Leakage Sleep Replay
    mem_warmup_frac: float = 0.15
    mem_dropout: float = 0.50
    mem_chunk_size: int = 256
    mem_k_tokens: int = 96
    mem_refresh_every: int = 2_000
    mem_exclude_self_window: bool = True
    use_dense_mem_train: bool = False
    async_mem_prefetch: bool = True
    sleep_replay_prob: float = 0.0
    mem_copy_prob: float = 0.0
    infonce_weight: float = 0.10
    clamp_null_mem_bias: bool = True
    null_mem_bias_min: float = -2.5
    null_mem_bias_max: float = 1.5
    init_from_checkpoint: str | None = None
    reset_null_mem_bias: bool = False
    reset_null_mem_bias_value: float = 0.5
    # P5: Teacher-Free Online Self-RHO-1 & Frequency Floor
    use_freq_floor: bool = False
    ref_nll_dir: str | None = None
    shards_dir: str | None = None
    phase_a_shards_dir: str | None = None
    anneal_shards_dir: str | None = None
    phase_a_frac: float = 0.20
    store_dir: str | None = None
    use_amp_bf16: bool = True
    use_normuon: bool = True
    use_cautious_wd: bool = True
    ema_decay: float = 0.995
    log_every: int = 20
    eval_every: int = 200
    save_every: int = 0
    resume: bool = False
    print_progress: bool = False
    seed: int = 42


def build_model_from_tier(
    arch: str,
    tier: str,
    *,
    use_null_mem_bias: bool = False,
    use_reg_jepa: bool = False,
    vocab_size: int | None = None,
) -> DenseBaselineLM | RecursiveSLM:
    arch_norm = arch.lower()
    if arch_norm == "m0":
        key = tier if tier in DENSE_BASELINES else f"M0-{tier}"
        if key not in DENSE_BASELINES:
            raise ValueError(f"Unknown M0 baseline tier: {tier}")
        cfg = DENSE_BASELINES[key]
        if vocab_size is not None:
            cfg = replace(cfg, vocab_size=vocab_size)
        return DenseBaselineLM(cfg)
    if arch_norm == "m1":
        if tier not in RECURSIVE_TIERS:
            raise ValueError(f"Unknown M1 recursive tier: {tier}")
        cfg = replace(
            RECURSIVE_TIERS[tier],
            use_episodic_memory=False,
            use_reg_jepa=use_reg_jepa,
        )
        if vocab_size is not None:
            cfg = replace(cfg, vocab_size=vocab_size)
        return RecursiveSLM(cfg)
    if arch_norm == "m2":
        if tier not in RECURSIVE_TIERS:
            raise ValueError(f"Unknown M2 recursive tier: {tier}")
        cfg = replace(
            RECURSIVE_TIERS[tier],
            use_episodic_memory=True,
            use_null_mem_bias=use_null_mem_bias,
            use_reg_jepa=use_reg_jepa,
        )
        if vocab_size is not None:
            cfg = replace(cfg, vocab_size=vocab_size)
        return RecursiveSLM(cfg)
    if arch_norm == "m3":
        key = tier if tier in RECURSIVE_M3_TIERS else f"M3-{tier}"
        if key not in RECURSIVE_M3_TIERS:
            raise ValueError(f"Unknown M3 recursive tier: {tier} (choose from {', '.join(RECURSIVE_M3_TIERS)})")
        cfg = RECURSIVE_M3_TIERS[key]
        if cfg.unified and vocab_size not in (None, cfg.vocab_size):
            raise ValueError("Unified 2M requires the 8192-token vocabulary")
        if vocab_size is not None:
            cfg = replace(cfg, vocab_size=vocab_size)
        return RecursiveSLM(cfg)
    raise ValueError(f"Unsupported arch '{arch}'; choose 'm0', 'm1', 'm2', or 'm3'")


def train_loop(
    model: DenseBaselineLM | RecursiveSLM,
    train_dataset: MemmapShardDataset,
    collator: DevelopmentalCollator,
    cfg: TrainConfig,
    *,
    val_dataset: MemmapShardDataset | None = None,
    phase_a_dataset: MemmapShardDataset | None = None,
    anneal_dataset: MemmapShardDataset | None = None,
    device: torch.device | str | None = None,
    out_dir: str | Path | None = None,
    episodic_store: TokenIdEpisodicStore | None = None,
    tokenizer: DevelopmentalTokenizer | None = None,
    ref_nll_dataset: MemmapRefNllDataset | None = None,
    phase_a_ref_nll_dataset: MemmapRefNllDataset | None = None,
    anneal_ref_nll_dataset: MemmapRefNllDataset | None = None,
    vocab_weight_floor: np.ndarray | None = None,
) -> dict[str, object]:
    """Run full-BPTT fp32-master / bf16-autocast training with Muon + AdamW, WSD, and CooldownEMA."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)  # Keep master weights strictly in fp32!

    optim = HybridMuonAdamW(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        use_normuon=cfg.use_normuon,
        use_cautious_wd=cfg.use_cautious_wd,
    )
    sched = WSDSchedule(total_steps=cfg.total_steps, warmup_steps=cfg.warmup_steps, decay_steps=cfg.decay_steps)
    ema = CooldownEMA(model, start_step=sched.decay_start_step, decay=cfg.ema_decay)

    amp_enabled = cfg.use_amp_bf16 and dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    n_windows = len(train_dataset)
    if n_windows < 1:
        raise ValueError("train_dataset contains zero complete windows.")
    if ref_nll_dataset is not None and len(ref_nll_dataset) < n_windows:
        raise ValueError(f"ref_nll_dataset ({len(ref_nll_dataset)}) has fewer windows than train_dataset ({n_windows})")
    if phase_a_dataset is not None:
        if len(phase_a_dataset) < 1:
            raise ValueError("phase_a_dataset contains zero complete windows.")
        if phase_a_ref_nll_dataset is not None and len(phase_a_ref_nll_dataset) < len(phase_a_dataset):
            raise ValueError(
                f"phase_a_ref_nll_dataset ({len(phase_a_ref_nll_dataset)}) has fewer windows "
                f"than phase_a_dataset ({len(phase_a_dataset)})"
            )
    if anneal_dataset is not None:
        if len(anneal_dataset) < 1:
            raise ValueError("anneal_dataset contains zero complete windows.")
        if anneal_ref_nll_dataset is not None and len(anneal_ref_nll_dataset) < len(anneal_dataset):
            raise ValueError(
                f"anneal_ref_nll_dataset ({len(anneal_ref_nll_dataset)}) has fewer windows "
                f"than anneal_dataset ({len(anneal_dataset)})"
            )

    anneal_start_step = sched.decay_start_step if anneal_dataset is not None else cfg.total_steps
    phase_a_end_step = (
        max(0, min(anneal_start_step, int(round(cfg.total_steps * cfg.phase_a_frac))))
        if phase_a_dataset is not None
        else 0
    )
    has_curriculum_phases = (phase_a_dataset is not None) or (anneal_dataset is not None)

    def _select_phase_for_step(
        step_idx: int,
    ) -> tuple[str, float, MemmapShardDataset, MemmapRefNllDataset | None]:
        if anneal_dataset is not None and step_idx >= anneal_start_step:
            return "phase_c_anneal", 2.0, anneal_dataset, anneal_ref_nll_dataset
        if phase_a_dataset is not None and step_idx < phase_a_end_step:
            return "phase_a", 0.0, phase_a_dataset, phase_a_ref_nll_dataset
        return "phase_b", 1.0, train_dataset, ref_nll_dataset

    mem_warmup_steps = int(cfg.total_steps * cfg.mem_warmup_frac)
    use_mem = (
        isinstance(model, RecursiveSLM)
        and model.cfg.use_episodic_memory
        and episodic_store is not None
        and tokenizer is not None
        and len(episodic_store) > 0
    )

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    started = perf_counter()
    elapsed_offset = 0.0
    start_step = 0
    total_tokens_seen = 0
    history: list[dict[str, float]] = []

    latest_ckpt_path = (out_path / "checkpoint_latest.pt") if out_path is not None else None
    resuming_now = bool(cfg.resume and latest_ckpt_path is not None and latest_ckpt_path.exists())
    if resuming_now:
        assert latest_ckpt_path is not None
        ckpt = torch.load(latest_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optim.load_state_dict(ckpt["optim_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"], device=dev)
        start_step = int(ckpt["next_step"])
        total_tokens_seen = int(ckpt.get("total_tokens_seen", 0))
        elapsed_offset = float(ckpt.get("elapsed_seconds", 0.0))
        history = list(ckpt.get("history", []))
        if "py_rng_state" in ckpt:
            rng.setstate(ckpt["py_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if dev.type == "cuda" and "cuda_rng_state" in ckpt and ckpt["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), dev)
        if cfg.print_progress:
            print(
                f"Resumed {cfg.arch.upper()}-{cfg.tier} from step {start_step}/{cfg.total_steps} "
                f"({total_tokens_seen / 1e6:.1f}M tok, {elapsed_offset:.1f}s elapsed)",
                flush=True,
            )
    elif cfg.init_from_checkpoint is not None:
        init_ckpt = torch.load(Path(cfg.init_from_checkpoint), map_location=dev, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        model.to(dev)
        if isinstance(model, RecursiveSLM):
            model.core.unmerge_entry_lora()
            if cfg.reset_null_mem_bias and model.null_mem_bias is not None:
                with torch.no_grad():
                    model.null_mem_bias.fill_(float(cfg.reset_null_mem_bias_value))
        if cfg.clamp_null_mem_bias and isinstance(model, RecursiveSLM):
            model.clamp_null_mem_bias(min_val=cfg.null_mem_bias_min, max_val=cfg.null_mem_bias_max)
        if cfg.print_progress:
            bias_val = (
                f"{model.null_mem_bias.item():.3f}"
                if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None
                else "N/A"
            )
            print(
                f"Initialized {cfg.arch.upper()}-{cfg.tier} weights from {cfg.init_from_checkpoint} "
                f"(null_mem_bias={bias_val})",
                flush=True,
            )

    def _atomic_save(obj: object, target: Path) -> None:
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, target)

    def _atomic_write_json(data: dict[str, object], target: Path) -> None:
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, target)

    def _build_summary(*, status: str, val_loss: float | None = None) -> dict[str, object]:
        elapsed_total = elapsed_offset + (perf_counter() - started)
        peak_vram_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if dev.type == "cuda" else 0.0
        return {
            "status": status,
            "config": asdict(cfg),
            "vocab_size": int(model.cfg.vocab_size),
            "device": str(dev),
            "inference_params": sum(p.numel() for p in model.inference_parameters()),
            "total_tokens_seen": total_tokens_seen,
            "elapsed_seconds": round(elapsed_total, 3),
            "gpu_hours": round(elapsed_total / 3600.0, 5),
            "avg_tok_per_sec": round(total_tokens_seen / max(1e-6, elapsed_total), 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "final_train_loss": history[-1]["loss"] if history else None,
            "val_loss": round(val_loss, 5) if val_loss is not None else None,
            "null_mem_bias": (
                round(float(model.null_mem_bias.detach().item()), 5)
                if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None
                else None
            ),
            "curriculum_phases": {
                "phase_a_end_step": phase_a_end_step,
                "anneal_start_step": anneal_start_step,
            },
            "optim_param_counts": optim.param_counts,
            "history": history,
        }

    # If resuming inside Phase 1b with dense training retrieval enabled, refresh dense keys first.
    if (
        start_step > mem_warmup_steps
        and use_mem
        and cfg.use_dense_mem_train
        and isinstance(model, RecursiveSLM)
        and episodic_store is not None
        and tokenizer is not None
    ):
        model.refresh_store_dense_keys(episodic_store, device=dev, pad_id=tokenizer.pad_id)

    def _prepare_cpu_microbatch(
        indices: list[int],
        *,
        dataset: MemmapShardDataset,
        ref_ds: MemmapRefNllDataset | None,
        mem_active: bool,
        bm25_w: float,
        is_sleep: bool,
        is_mem_copy: bool,
        sleep_seed: int,
    ) -> tuple[CollatedBatch, EpisodicMemoryBatch | None, bool]:
        if is_mem_copy and tokenizer is not None:
            mc_batch, mc_mem = build_memory_copy_batch(
                tokenizer,
                batch_size=cfg.batch_size,
                rng=random.Random(sleep_seed),
                reg_ids=tokenizer.reg_ids,
                mtp_k=collator.mtp_k,
                chunk_size=cfg.mem_chunk_size,
                k_mem=cfg.mem_k_tokens,
            )
            return mc_batch, mc_mem, True

        if is_sleep and episodic_store is not None and tokenizer is not None:
            built_sleep = build_sleep_bridge_batch(
                episodic_store,
                tokenizer,
                batch_size=cfg.batch_size,
                rng=random.Random(sleep_seed),
                reg_ids=tokenizer.reg_ids,
                mtp_k=collator.mtp_k,
                chunk_size=cfg.mem_chunk_size,
                k_mem=cfg.mem_k_tokens,
            )
            if built_sleep is not None:
                return built_sleep[0], built_sleep[1], True

        windows = [dataset[i] for i in indices]
        raw_ref = [ref_ds[i] for i in indices] if ref_ds is not None else None
        batch = collator.collate_batch(
            windows,
            raw_ref_nll=raw_ref,
            vocab_weight_floor=vocab_weight_floor,
        )

        # Strictly disable [MEM] on Prefix-LM FIM batches so removed spans can never leak via retrieval.
        mem_built: EpisodicMemoryBatch | None = None
        if (
            mem_active
            and batch.mode != "prefix_fim"
            and not cfg.use_dense_mem_train
            and episodic_store is not None
            and tokenizer is not None
        ):
            mem_built = build_training_memory_batch(
                batch.input_ids,
                episodic_store,
                tokenizer,
                chunk_size=cfg.mem_chunk_size,
                k_mem=cfg.mem_k_tokens,
                prefix_len=batch.prefix_len,
                bm25_weight=bm25_w,
                exclude_self_window=cfg.mem_exclude_self_window,
            )
        return batch, mem_built, False

    # Pre-warm the sparse BM25 matrix on the main thread before spawning prefetch worker threads.
    if use_mem and episodic_store is not None:
        episodic_store._ensure_sparse_index()

    # Cross-step async CPU prefetch overlaps multiple microbatches with GPU compute.
    use_async = cfg.async_mem_prefetch and not cfg.use_dense_mem_train and start_step < cfg.total_steps
    prefetch_workers = min(2, max(1, cfg.grad_accum_steps))
    prefetcher = AsyncMemoryPrefetcher(max_workers=prefetch_workers) if use_async else None

    _StepPlan = tuple[
        int,
        bool,
        bool,
        bool,
        float,
        list[tuple[list[int], int]],
        str,
        float,
        MemmapShardDataset,
        MemmapRefNllDataset | None,
    ]

    def _sample_step_plan(step_idx: int) -> _StepPlan:
        phase_name_s, phase_id_s, ds_cur, ref_ds_cur = _select_phase_for_step(step_idx)
        n_cur = len(ds_cur)
        sampled_r_s = rng.randint(cfg.r_train_min, cfg.r_train_max) if isinstance(model, RecursiveSLM) else 0
        in_mem_s = use_mem and step_idx >= mem_warmup_steps
        is_sleep_s = in_mem_s and cfg.sleep_replay_prob > 0.0 and (rng.random() < cfg.sleep_replay_prob)
        mem_act_s = is_sleep_s or (in_mem_s and (rng.random() >= cfg.mem_dropout))
        is_mem_copy_s = (
            mem_act_s and (not is_sleep_s) and cfg.mem_copy_prob > 0.0 and (rng.random() < cfg.mem_copy_prob)
        )
        ep_prog_s = max(0.0, float(step_idx - mem_warmup_steps) / float(max(1, cfg.total_steps - mem_warmup_steps)))
        bm25_w_s = 0.7 - 0.2 * ep_prog_s
        specs_s = [
            ([rng.randrange(n_cur) for _ in range(cfg.batch_size)], rng.randrange(1 << 30))
            for _ in range(cfg.grad_accum_steps)
        ]
        return (
            sampled_r_s,
            is_sleep_s,
            is_mem_copy_s,
            mem_act_s,
            bm25_w_s,
            specs_s,
            phase_name_s,
            phase_id_s,
            ds_cur,
            ref_ds_cur,
        )

    def _submit_micro(plan: _StepPlan, m_i: int) -> None:
        assert prefetcher is not None
        _, is_sleep_p, is_mc_p, mem_act_p, bm25_w_p, specs_p, _, _, ds_p, ref_ds_p = plan
        idxs_p, seed_p = specs_p[m_i]

        def _task(
            _i: list[int] = idxs_p,
            _s: int = seed_p,
            _m: bool = mem_act_p,
            _b: float = bm25_w_p,
            _sl: bool = is_sleep_p,
            _mc: bool = is_mc_p,
            _ds: MemmapShardDataset = ds_p,
            _rds: MemmapRefNllDataset | None = ref_ds_p,
        ) -> tuple[CollatedBatch, EpisodicMemoryBatch | None, bool]:
            return _prepare_cpu_microbatch(
                _i,
                dataset=_ds,
                ref_ds=_rds,
                mem_active=_m,
                bm25_w=_b,
                is_sleep=_sl,
                is_mem_copy=_mc,
                sleep_seed=_s,
            )

        prefetcher.submit(_task)

    model.train()
    try:
        cur_plan = _sample_step_plan(start_step) if (prefetcher is not None and start_step < cfg.total_steps) else None
        if prefetcher is not None and cur_plan is not None:
            for init_m in range(min(prefetch_workers, cfg.grad_accum_steps)):
                _submit_micro(cur_plan, init_m)

        for step in range(start_step, cfg.total_steps):
            mult = sched.lr_multiplier(step)
            optim.set_lr_multiplier(mult)
            optim.zero_grad(set_to_none=True)

            # Periodic k_ep_index refresh during Phase 1b when online dense retrieval is active.
            if (
                use_mem
                and cfg.use_dense_mem_train
                and isinstance(model, RecursiveSLM)
                and episodic_store is not None
                and tokenizer is not None
                and step >= mem_warmup_steps
                and (step == mem_warmup_steps or (cfg.mem_refresh_every > 0 and step % cfg.mem_refresh_every == 0))
            ):
                model.refresh_store_dense_keys(episodic_store, device=dev, pad_id=tokenizer.pad_id)

            step_loss = 0.0
            active_plan = cur_plan if cur_plan is not None else _sample_step_plan(step)
            (
                sampled_r,
                is_sleep_step,
                is_mem_copy_step,
                mem_active_step,
                bm25_w,
                micro_specs,
                phase_name,
                phase_id,
                step_ds,
                step_ref_ds,
            ) = active_plan

            will_save_after_step = (
                latest_ckpt_path is not None
                and cfg.save_every > 0
                and (step + 1) % cfg.save_every == 0
                and (step + 1) < cfg.total_steps
            )
            next_plan: _StepPlan | None = None
            next_submitted_m = 0

            for m_idx in range(cfg.grad_accum_steps):
                if prefetcher is not None:
                    batch, mem_built, has_infonce_targets = prefetcher.take()
                    next_cur_m = m_idx + prefetch_workers
                    if next_cur_m < cfg.grad_accum_steps:
                        _submit_micro(active_plan, next_cur_m)
                    elif (step + 1) < cfg.total_steps and not will_save_after_step:
                        if next_plan is None:
                            next_plan = _sample_step_plan(step + 1)
                        if next_submitted_m < cfg.grad_accum_steps:
                            _submit_micro(next_plan, next_submitted_m)
                            next_submitted_m += 1
                else:
                    cur_idxs, cur_seed = micro_specs[m_idx]
                    batch, mem_built, has_infonce_targets = _prepare_cpu_microbatch(
                        cur_idxs,
                        dataset=step_ds,
                        ref_ds=step_ref_ds,
                        mem_active=mem_active_step,
                        bm25_w=bm25_w,
                        is_sleep=is_sleep_step,
                        is_mem_copy=is_mem_copy_step,
                        sleep_seed=cur_seed,
                    )

                inp = torch.from_numpy(batch.input_ids).to(dev, non_blocking=True)
                ntp_lbl = torch.from_numpy(batch.ntp_labels).to(dev, non_blocking=True)
                mtp_lbl = torch.from_numpy(batch.mtp_labels).to(dev, non_blocking=True)
                allow = (
                    torch.from_numpy(batch.attention_allow_mask).to(dev, non_blocking=True)
                    if batch.attention_allow_mask is not None
                    else None
                )
                ntp_ref_t = (
                    torch.from_numpy(batch.ntp_ref_nll).to(dev, non_blocking=True)
                    if batch.ntp_ref_nll is not None
                    else None
                )
                mtp_ref_t = (
                    torch.from_numpy(batch.mtp_ref_nll).to(dev, non_blocking=True)
                    if batch.mtp_ref_nll is not None
                    else None
                )
                ntp_flr_t = (
                    torch.from_numpy(batch.ntp_weight_floor).to(dev, non_blocking=True)
                    if batch.ntp_weight_floor is not None
                    else None
                )
                mtp_flr_t = (
                    torch.from_numpy(batch.mtp_weight_floor).to(dev, non_blocking=True)
                    if batch.mtp_weight_floor is not None
                    else None
                )

                # Optional online dense query retrieval path (computed safely on the main GPU thread).
                if (
                    mem_built is None
                    and mem_active_step
                    and cfg.use_dense_mem_train
                    and not has_infonce_targets
                    and batch.mode != "prefix_fim"
                    and isinstance(model, RecursiveSLM)
                    and episodic_store is not None
                    and tokenizer is not None
                ):
                    dense_q_np = None
                    if episodic_store.num_dense_keys > 0:
                        q_end = min(inp.shape[1], batch.prefix_len if batch.prefix_len is not None else 128)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                            dense_q_np = model.encode_query_vector(inp[:, :q_end]).cpu().numpy()
                    mem_built = build_training_memory_batch(
                        batch.input_ids,
                        episodic_store,
                        tokenizer,
                        chunk_size=cfg.mem_chunk_size,
                        k_mem=cfg.mem_k_tokens,
                        prefix_len=batch.prefix_len,
                        bm25_weight=bm25_w,
                        dense_queries=dense_q_np,
                        exclude_self_window=cfg.mem_exclude_self_window,
                    )

                mem_batch = mem_built.to(dev) if mem_built is not None else None

                ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
                with ctx:
                    if isinstance(model, RecursiveSLM):
                        loss, _ = model.compute_loss(
                            inp,
                            ntp_lbl,
                            mtp_lbl,
                            num_loops=sampled_r,
                            attention_allow_mask=allow,
                            mtp_weight=cfg.mtp_weight,
                            chunk_tokens=cfg.ce_chunk_tokens,
                            checkpoint_loops=True,
                            mem_batch=mem_batch,
                            deep_supervision=cfg.deep_supervision,
                            deep_sup_weight=cfg.deep_sup_weight,
                            jepa_weight=cfg.jepa_weight,
                            prefix_len=batch.prefix_len,
                            fixed_point_weight=cfg.fixed_point_weight,
                            infonce_weight=(cfg.infonce_weight if has_infonce_targets else 0.0),
                            ntp_ref_nll=ntp_ref_t,
                            mtp_ref_nll=mtp_ref_t,
                            ntp_weight_floor=ntp_flr_t,
                            mtp_weight_floor=mtp_flr_t,
                        )
                    else:
                        loss, _ = model.compute_loss(
                            inp,
                            ntp_lbl,
                            mtp_lbl,
                            attention_allow_mask=allow,
                            mtp_weight=cfg.mtp_weight,
                            chunk_tokens=cfg.ce_chunk_tokens,
                            ntp_ref_nll=ntp_ref_t,
                            mtp_ref_nll=mtp_ref_t,
                            ntp_weight_floor=ntp_flr_t,
                            mtp_weight_floor=mtp_flr_t,
                        )
                    scaled_loss = loss / float(cfg.grad_accum_steps)

                scaled_loss.backward()
                step_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)
                total_tokens_seen += int(inp.numel())

            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
            if cfg.clamp_null_mem_bias and isinstance(model, RecursiveSLM):
                model.clamp_null_mem_bias(min_val=cfg.null_mem_bias_min, max_val=cfg.null_mem_bias_max)
            ema.update(model, step=step)

            if step == 0 or (step + 1) % cfg.log_every == 0 or step == cfg.total_steps - 1:
                elapsed = max(1e-6, elapsed_offset + (perf_counter() - started))
                rec: dict[str, float] = {
                    "step": float(step + 1),
                    "loss": round(step_loss, 5),
                    "lr": cfg.lr * mult,
                    "tokens_seen": float(total_tokens_seen),
                    "tok_per_sec": round(total_tokens_seen / elapsed, 1),
                    "num_loops": float(sampled_r),
                    "phase_id": phase_id,
                }
                if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None:
                    rec["null_mem_bias"] = round(float(model.null_mem_bias.detach().item()), 4)
                history.append(rec)
                if out_path is not None:
                    _atomic_write_json(_build_summary(status="running"), out_path / "train_summary.json")
                if cfg.print_progress:
                    rem_steps = cfg.total_steps - (step + 1)
                    sec_per_step = elapsed / float(step + 1)
                    eta_min = (rem_steps * sec_per_step) / 60.0
                    phase_tag = f" phase={phase_name}" if has_curriculum_phases else ""
                    bias_tag = (
                        f" null_bias={model.null_mem_bias.item():+.2f}"
                        if isinstance(model, RecursiveSLM) and model.null_mem_bias is not None
                        else ""
                    )
                    print(
                        f"[{cfg.arch.upper()}-{cfg.tier} step {step + 1}/{cfg.total_steps}{phase_tag}] "
                        f"loss={step_loss:.4f} lr={cfg.lr * mult:.2e}{bias_tag} "
                        f"tok={total_tokens_seen / 1e6:.1f}M ({total_tokens_seen / elapsed / 1e3:.1f}k/s) "
                        f"eta={eta_min:.1f}m",
                        flush=True,
                    )

            if (
                latest_ckpt_path is not None
                and cfg.save_every > 0
                and (step + 1) % cfg.save_every == 0
                and (step + 1) < cfg.total_steps
            ):
                _atomic_save(
                    {
                        "arch": cfg.arch,
                        "tier": cfg.tier,
                        "model_cfg": asdict(model.cfg),
                        "next_step": step + 1,
                        "total_tokens_seen": total_tokens_seen,
                        "elapsed_seconds": elapsed_offset + (perf_counter() - started),
                        "model_state_dict": model.state_dict(),
                        "optim_state_dict": optim.state_dict(),
                        "ema_state_dict": ema.state_dict(),
                        "history": history,
                        "py_rng_state": rng.getstate(),
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                        "summary": _build_summary(status="running"),
                    },
                    latest_ckpt_path,
                )
            if prefetcher is not None and (step + 1) < cfg.total_steps:
                if next_plan is None:
                    next_plan = _sample_step_plan(step + 1)
                while next_submitted_m < min(prefetch_workers, cfg.grad_accum_steps):
                    _submit_micro(next_plan, next_submitted_m)
                    next_submitted_m += 1
                cur_plan = next_plan
            else:
                cur_plan = None
    finally:
        if prefetcher is not None:
            prefetcher.close()

    ema.apply_to(model)

    # Refresh in-memory store dense keys once with the final EMA weights if an episodic store is attached.
    if use_mem and isinstance(model, RecursiveSLM) and episodic_store is not None and tokenizer is not None:
        model.refresh_store_dense_keys(episodic_store, device=dev, pad_id=tokenizer.pad_id)

    # Evaluate validation NLL across evenly strided windows spanning the entire validation shard.
    val_loss: float | None = None
    if val_dataset is not None and len(val_dataset) > 0:
        model.eval()
        with torch.no_grad():
            n_total_val = len(val_dataset)
            n_val = min(n_total_val, max(64, cfg.batch_size))
            if n_val == n_total_val:
                val_indices = list(range(n_total_val))
            else:
                val_indices = [int(round(i * (n_total_val - 1) / float(n_val - 1))) for i in range(n_val)]

            val_chunk = min(16, max(1, cfg.batch_size))
            loss_sum = 0.0
            n_batches = 0
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
            for v_start in range(0, len(val_indices), val_chunk):
                chunk_idx = val_indices[v_start : v_start + val_chunk]
                val_batch = collator.collate_batch([val_dataset[i] for i in chunk_idx], force_mode="causal_ntp")
                v_inp = torch.from_numpy(val_batch.input_ids).to(dev)
                v_ntp = torch.from_numpy(val_batch.ntp_labels).to(dev)
                with ctx:
                    if isinstance(model, RecursiveSLM):
                        vl, _ = model.compute_loss(
                            v_inp, v_ntp, None, num_loops=cfg.r_train_max, mtp_weight=0.0, checkpoint_loops=False
                        )
                    else:
                        vl, _ = model.compute_loss(v_inp, v_ntp, None, mtp_weight=0.0)
                loss_sum += float(vl.item())
                n_batches += 1
            val_loss = loss_sum / float(max(1, n_batches))

    summary = _build_summary(status="completed", val_loss=val_loss)

    if out_path is not None:
        _atomic_save(
            {
                "arch": cfg.arch,
                "tier": cfg.tier,
                "model_cfg": asdict(model.cfg),
                "model_state_dict": model.state_dict(),
                "summary": summary,
            },
            out_path / "checkpoint_final.pt",
        )
        _atomic_write_json(summary, out_path / "train_summary.json")

    return summary


def _verify_stage_tokenizer_compat(
    stage_dir: Path,
    stage_manifest: dict[str, object],
    base_tok: DevelopmentalTokenizer,
    *,
    stage_label: str,
) -> None:
    """Fail fast if a curriculum stage was sharded with a different tokenizer or vocab_size."""
    stage_vocab = int(stage_manifest.get("vocab_size", -1))  # type: ignore[arg-type]
    if stage_vocab != base_tok.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size mismatch for {stage_label} ({stage_dir}): "
            f"stage has vocab_size={stage_vocab}, base tokenizer has vocab_size={base_tok.vocab_size}"
        )
    extra = stage_manifest.get("extra")
    tok_name = extra.get("tokenizer") if isinstance(extra, dict) else None
    if isinstance(tok_name, str):
        stage_tok_path = stage_dir / tok_name
        if stage_tok_path.exists():
            stage_tok = DevelopmentalTokenizer.load(stage_tok_path)
            if stage_tok.vocab_size != base_tok.vocab_size or stage_tok.uses_caps_shift != base_tok.uses_caps_shift:
                raise ValueError(
                    f"Tokenizer configuration mismatch for {stage_label} ({stage_dir}): "
                    f"vocab_size/caps_shift differ from base tokenizer"
                )
            for tid in range(base_tok.vocab_size):
                if stage_tok.id_to_token(tid) != base_tok.id_to_token(tid):
                    raise ValueError(
                        f"Tokenizer ID mapping mismatch for {stage_label} ({stage_dir}) at token ID {tid}: "
                        f"stage={stage_tok.id_to_token(tid)!r} vs base={base_tok.id_to_token(tid)!r}"
                    )


def _load_stage_shards(
    stage_dir: Path,
    base_tok: DevelopmentalTokenizer,
    *,
    stage_label: str,
) -> tuple[list[Path], list[Path]]:
    stage_manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
    _verify_stage_tokenizer_compat(stage_dir, stage_manifest, base_tok, stage_label=stage_label)
    train_paths = [stage_dir / name for name in stage_manifest["train_shards"]]
    val_paths = [stage_dir / name for name in stage_manifest["val_shards"]]
    return train_paths, val_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train M0 dense or M1/M2/M3 recursive dev-slm on uint16 shards.")
    parser.add_argument(
        "--shards-dir",
        type=Path,
        required=True,
        help="Directory with manifest.json & .bin shards, OR a WSD curriculum root with curriculum_manifest.json",
    )
    parser.add_argument("--phase-a-shards-dir", type=Path, default=None, help="Optional Phase A grammar shards dir")
    parser.add_argument("--anneal-shards-dir", type=Path, default=None, help="Optional Phase C WSD anneal shards dir")
    parser.add_argument("--phase-a-frac", type=float, default=None, help="Fraction of steps in Phase A (default 0.20)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & metrics")
    parser.add_argument("--arch", choices=("m0", "m1", "m2", "m3"), default="m3")
    parser.add_argument("--tier", default="10M")
    parser.add_argument("--store-dir", type=Path, default=None, help="Pre-populated episodic store dir for M2/M3")
    parser.add_argument("--total-steps", type=int, default=1_000)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--decay-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--prefix-lm-prob", type=float, default=0.15)
    parser.add_argument("--fim-prob", type=float, default=0.10)
    parser.add_argument("--prefix-sentence-shuffle-prob", type=float, default=0.0)
    parser.add_argument("--deep-supervision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deep-sup-weight", type=float, default=0.30)
    parser.add_argument("--jepa-weight", type=float, default=0.02)
    parser.add_argument("--fixed-point-weight", type=float, default=0.0)
    parser.add_argument("--use-null-mem-bias", action="store_true", help="Enable learnable [NULL_MEM] bias on M2")
    parser.add_argument("--use-reg-jepa", action="store_true", help="Enable train-only <reg_0..1> JEPA on M1/M2")
    parser.add_argument("--mem-warmup-frac", type=float, default=0.15, help="Fraction of steps before [MEM] activates")
    parser.add_argument("--mem-dropout", type=float, default=0.50)
    parser.add_argument("--mem-chunk-size", type=int)
    parser.add_argument("--mem-k-tokens", type=int, default=96)
    parser.add_argument("--mem-refresh-every", type=int, default=2_000)
    parser.add_argument("--use-dense-mem-train", action="store_true", help="Use live dense queries during training")
    parser.add_argument("--no-async-mem-prefetch", action="store_true", help="Disable async CPU memory prefetcher")
    parser.add_argument("--sleep-replay-prob", type=float, default=0.08)
    parser.add_argument(
        "--mem-copy-prob",
        type=float,
        default=None,
        help="Fraction of memory-active steps using Memory-Copy + Distractor-Rejection batches (default 0.22)",
    )
    parser.add_argument("--infonce-weight", type=float, default=0.10)
    parser.add_argument("--clamp-null-mem-bias", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--null-mem-bias-min", type=float, default=-2.5)
    parser.add_argument("--null-mem-bias-max", type=float, default=1.5)
    parser.add_argument(
        "--init-from-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights from an existing checkpoint_final.pt with a fresh optimizer/WSD schedule",
    )
    parser.add_argument(
        "--reset-null-mem-bias",
        action="store_true",
        help="When initializing from checkpoint, reset null_mem_bias to 0.5",
    )
    parser.add_argument("--reset-null-mem-bias-value", type=float, default=0.5)
    parser.add_argument("--use-freq-floor", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use-normuon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cautious-wd", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ref-nll-dir", type=Path, default=None, help="Optional Self-RHO-1 *.ref_nll.u8 dir")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--resume", action="store_true", help="Resume from out-dir/checkpoint_latest.pt if present")
    parser.add_argument("--print-progress", action="store_true", help="Print live step progress to stdout")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    unified = args.arch == "m3" and args.tier in ("2M-UNIFIED", "M3-2M-UNIFIED")
    if args.mem_chunk_size is None:
        args.mem_chunk_size = 128 if unified else 256
    if args.use_freq_floor is None:
        args.use_freq_floor = not unified
    if unified and (args.use_freq_floor or args.ref_nll_dir is not None):
        parser.error("Unified sequence likelihood requires unweighted labels")

    curr_manifest_path = args.shards_dir / "curriculum_manifest.json"
    flat_manifest_path = args.shards_dir / "manifest.json"
    is_curriculum_root = curr_manifest_path.exists() and not flat_manifest_path.exists()

    phase_a_dir: Path | None = args.phase_a_shards_dir
    anneal_dir: Path | None = args.anneal_shards_dir
    phase_c_default_frac = 0.20

    if is_curriculum_root:
        curr = json.loads(curr_manifest_path.read_text(encoding="utf-8"))
        tok = DevelopmentalTokenizer.load(args.shards_dir / curr["tokenizer"])
        stages = curr["stages"]
        phase_b_dir = args.shards_dir / stages["phase_b"]
        if phase_a_dir is None and "phase_a" in stages:
            phase_a_dir = args.shards_dir / stages["phase_a"]
        if anneal_dir is None and "phase_c" in stages:
            anneal_dir = args.shards_dir / stages["phase_c"]
        phase_a_frac = (
            float(args.phase_a_frac) if args.phase_a_frac is not None else float(curr.get("phase_a_frac", 0.20))
        )
        phase_c_default_frac = float(curr.get("phase_c_frac", 0.20))
        train_shard_paths, val_shard_paths = _load_stage_shards(phase_b_dir, tok, stage_label="phase_b")
    else:
        manifest = json.loads(flat_manifest_path.read_text(encoding="utf-8"))
        tok = DevelopmentalTokenizer.load(args.shards_dir / manifest["extra"]["tokenizer"])
        train_shard_paths = [args.shards_dir / name for name in manifest["train_shards"]]
        val_shard_paths = [args.shards_dir / name for name in manifest["val_shards"]]
        phase_a_frac = float(args.phase_a_frac) if args.phase_a_frac is not None else 0.20

    train_ds = MemmapShardDataset(train_shard_paths, window_len=1025)

    phase_a_ds: MemmapShardDataset | None = None
    phase_a_train_paths: list[Path] = []
    if phase_a_dir is not None:
        phase_a_train_paths, phase_a_val_paths = _load_stage_shards(phase_a_dir, tok, stage_label="phase_a")
        phase_a_ds = MemmapShardDataset(phase_a_train_paths, window_len=1025)
        val_shard_paths.extend(phase_a_val_paths)

    anneal_ds: MemmapShardDataset | None = None
    anneal_train_paths: list[Path] = []
    if anneal_dir is not None:
        anneal_train_paths, anneal_val_paths = _load_stage_shards(anneal_dir, tok, stage_label="phase_c_anneal")
        anneal_ds = MemmapShardDataset(anneal_train_paths, window_len=1025)
        val_shard_paths.extend(anneal_val_paths)

    val_ds = MemmapShardDataset(val_shard_paths, window_len=1025) if val_shard_paths else None

    ref_nll_ds: MemmapRefNllDataset | None = None
    phase_a_ref_nll_ds: MemmapRefNllDataset | None = None
    anneal_ref_nll_ds: MemmapRefNllDataset | None = None
    if args.ref_nll_dir is not None:
        pb_ref_dir = (
            (args.ref_nll_dir / "phase_b")
            if (is_curriculum_root and (args.ref_nll_dir / "phase_b").is_dir())
            else args.ref_nll_dir
        )
        ref_paths = resolve_ref_nll_paths(train_shard_paths, pb_ref_dir, expected_vocab_size=tok.vocab_size)
        ref_nll_ds = MemmapRefNllDataset(ref_paths, window_len=1025)
        if phase_a_train_paths and (args.ref_nll_dir / "phase_a").is_dir():
            pa_ref_paths = resolve_ref_nll_paths(
                phase_a_train_paths, args.ref_nll_dir / "phase_a", expected_vocab_size=tok.vocab_size
            )
            phase_a_ref_nll_ds = MemmapRefNllDataset(pa_ref_paths, window_len=1025)
        if anneal_train_paths and (args.ref_nll_dir / "phase_c").is_dir():
            pc_ref_paths = resolve_ref_nll_paths(
                anneal_train_paths, args.ref_nll_dir / "phase_c", expected_vocab_size=tok.vocab_size
            )
            anneal_ref_nll_ds = MemmapRefNllDataset(pc_ref_paths, window_len=1025)

    all_train_shard_paths = [*phase_a_train_paths, *train_shard_paths, *anneal_train_paths]
    vocab_floor: np.ndarray | None = None
    if args.use_freq_floor:
        vocab_floor = build_token_freq_floor_table(all_train_shard_paths, tok, vocab_size=tok.vocab_size)

    digit_ids = [tid for d in "0123456789" if (tid := tok.token_to_id(d)) is not None]
    collator = DevelopmentalCollator(
        seq_len=1024,
        reg_ids=tok.reg_ids,
        boundary_token_ids=tok.boundary_token_ids,
        colon_token_id=tok.token_to_id(":"),
        eos_id=tok.eos_id,
        newline_token_id=tok.token_to_id("\n"),
        digit_token_ids=digit_ids,
        prefix_lm_prob=args.prefix_lm_prob,
        fim_prob=args.fim_prob,
        prefix_sentence_shuffle_prob=args.prefix_sentence_shuffle_prob,
        seed=args.seed,
    )
    warmup = args.warmup_steps if args.warmup_steps is not None else min(400, max(1, args.total_steps // 20))
    decay = (
        args.decay_steps
        if args.decay_steps is not None
        else max(1, int(round(args.total_steps * phase_c_default_frac)))
    )
    use_jepa_flag = args.use_reg_jepa or (args.arch == "m3")
    use_null_flag = args.use_null_mem_bias or (args.arch == "m3")
    eff_mem_copy_prob = (
        float(args.mem_copy_prob)
        if args.mem_copy_prob is not None
        else (0.22 if (args.arch in ("m2", "m3") and args.store_dir is not None) else 0.0)
    )

    cfg = TrainConfig(
        arch=args.arch,
        tier=args.tier,
        total_steps=args.total_steps,
        warmup_steps=warmup,
        decay_steps=decay,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        prefix_lm_prob=args.prefix_lm_prob,
        fim_prob=args.fim_prob,
        prefix_sentence_shuffle_prob=args.prefix_sentence_shuffle_prob,
        deep_supervision=args.deep_supervision and (args.arch != "m0"),
        deep_sup_weight=args.deep_sup_weight,
        jepa_weight=args.jepa_weight if use_jepa_flag else 0.0,
        fixed_point_weight=args.fixed_point_weight,
        use_null_mem_bias=use_null_flag,
        use_reg_jepa=use_jepa_flag,
        mem_warmup_frac=args.mem_warmup_frac,
        mem_dropout=args.mem_dropout,
        mem_chunk_size=args.mem_chunk_size,
        mem_k_tokens=args.mem_k_tokens,
        mem_refresh_every=args.mem_refresh_every,
        use_dense_mem_train=args.use_dense_mem_train,
        async_mem_prefetch=not args.no_async_mem_prefetch,
        sleep_replay_prob=args.sleep_replay_prob if args.store_dir is not None else 0.0,
        mem_copy_prob=eff_mem_copy_prob if args.store_dir is not None else 0.0,
        infonce_weight=args.infonce_weight,
        clamp_null_mem_bias=args.clamp_null_mem_bias,
        null_mem_bias_min=args.null_mem_bias_min,
        null_mem_bias_max=args.null_mem_bias_max,
        init_from_checkpoint=str(args.init_from_checkpoint) if args.init_from_checkpoint is not None else None,
        reset_null_mem_bias=args.reset_null_mem_bias,
        reset_null_mem_bias_value=args.reset_null_mem_bias_value,
        use_freq_floor=args.use_freq_floor,
        use_normuon=args.use_normuon,
        use_cautious_wd=args.use_cautious_wd,
        ref_nll_dir=str(args.ref_nll_dir) if args.ref_nll_dir is not None else None,
        shards_dir=str(args.shards_dir),
        phase_a_shards_dir=str(phase_a_dir) if phase_a_dir is not None else None,
        anneal_shards_dir=str(anneal_dir) if anneal_dir is not None else None,
        phase_a_frac=phase_a_frac,
        store_dir=str(args.store_dir) if args.store_dir is not None else None,
        log_every=args.log_every,
        save_every=args.save_every,
        resume=args.resume,
        print_progress=args.print_progress,
        seed=args.seed,
    )
    model = build_model_from_tier(
        cfg.arch,
        cfg.tier,
        use_null_mem_bias=cfg.use_null_mem_bias,
        use_reg_jepa=cfg.use_reg_jepa,
        vocab_size=tok.vocab_size,
    )
    store = TokenIdEpisodicStore.load(args.store_dir) if args.store_dir is not None else None
    summary = train_loop(
        model,
        train_ds,
        collator,
        cfg,
        val_dataset=val_ds,
        phase_a_dataset=phase_a_ds,
        anneal_dataset=anneal_ds,
        out_dir=args.out_dir,
        episodic_store=store,
        tokenizer=tok,
        ref_nll_dataset=ref_nll_ds,
        phase_a_ref_nll_dataset=phase_a_ref_nll_ds,
        anneal_ref_nll_dataset=anneal_ref_nll_ds,
        vocab_weight_floor=vocab_floor,
    )
    # Persist refreshed dense keys alongside the run output so post-run eval/workbench never recomputes them.
    if store is not None and store.num_dense_keys > 0 and args.out_dir is not None:
        ids_arr = np.asarray(sorted(store._dense_keys.keys()), dtype=np.int64)
        vecs_arr = np.stack([store._dense_keys[int(i)] for i in ids_arr], axis=0)
        np.savez(args.out_dir / "episodic_keys.npz", ids=ids_arr, keys=vecs_arr)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


def development_loss(model, prepared, loops):
    """Opt-in unified loss boundary shared by frozen checks and the future pilot."""
    if not model.cfg.unified or not 2 <= loops <= 8:
        raise ValueError("Expected unified tier at 2-8 loops")
    if model.core._merged_entry_weights is not None:
        raise ValueError("Unmerge inference adapters before optimization")
    from dev_slm.train.telemetry import BranchMetrics

    device = next(model.parameters()).device
    b = prepared.batch
    memory = prepared.memory.to(device) if prepared.memory is not None else None
    mask = torch.from_numpy(b.attention_allow_mask).to(device) if b.attention_allow_mask is not None else None
    inputs = [torch.from_numpy(a).to(device) for a in (b.input_ids, b.ntp_labels, b.mtp_labels)]
    started = perf_counter()
    with (
        BranchMetrics(model, prepared) as health,
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        loss, metrics = model.compute_loss(
            *inputs, num_loops=loops, attention_allow_mask=mask, checkpoint_loops=True, chunk_tokens=4096,
            mem_batch=memory, prefix_len=b.prefix_len, mtp_weight=.2, deep_supervision=loops >= 4,
            deep_sup_weight=.3, jepa_weight=.02 if b.prefix_len else 0,
            infonce_weight=.1 if memory is not None and memory.target_pos_ep_idx is not None else 0,
        )
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite developmental loss")
    metrics.update(health)
    if "sequence_loss" not in metrics:
        metrics["sequence_loss"] = metrics["vocab_ntp"]
    if "sequence_loss" in metrics:
        main = loss.item() - .02 * metrics.get("jepa_loss", 0.) - .1 * metrics.get("infonce_loss", 0.)
        if "deep_sup_loss" in metrics:
            main = (main - .3 * metrics["deep_sup_loss"]) / .7
        metrics["mtp"] = main - metrics["sequence_loss"]
    # Independent forward calls reset all convolution histories, read state, copy and MTP boundaries.
    # Weight each sub-batch by its own count of next-token decisions.
    if prepared.segments:
        count = int((b.ntp_labels != -100).sum())
        combined = count * loss
        sequence = count * metrics["sequence_loss"]
        for part in prepared.segments:
            tensors = [torch.from_numpy(a).to(device) for a in (part.input_ids, part.ntp_labels, part.mtp_labels)]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                term, segment_metrics = model.compute_loss(
                    *tensors, num_loops=loops, checkpoint_loops=True, chunk_tokens=4096,
                    mtp_weight=.2, deep_supervision=loops >= 4, deep_sup_weight=.3,
                    mem_batch=None, prefix_len=None, jepa_weight=0., infonce_weight=0.,
                )
            n = int((part.ntp_labels != -100).sum())
            sequence += n * segment_metrics["vocab_ntp"]
            combined = combined + n * term
            count += n
        if count != prepared.stats["scored"][0] or not torch.isfinite(combined):
            raise ValueError("Segment loss or accounting drift")
        loss = combined / count
        metrics["loss"] = loss.item()
        metrics["sequence_loss"] = sequence / count
        metrics["ntp_valid_tokens"] = float(count)
    metrics["sequence_loss_n"] = prepared.stats["scored"][0]
    elapsed = perf_counter() - started + prepared.stats["cpu_seconds"]
    return loss, dict(metrics, **prepared.stats, seconds=elapsed, positions_s=b.input_ids.size/elapsed,
                      targets_s=prepared.stats["scored"][0]/elapsed)



if __name__ == "__main__":
    raise SystemExit(main())
