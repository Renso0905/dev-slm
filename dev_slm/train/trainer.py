"""RTX 3080 (fp32 master + bf16 autocast) training loop for M0 Dense and M1 Recursive SLMs."""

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

import torch

from dev_slm.config import DENSE_BASELINES, RECURSIVE_TIERS
from dev_slm.data import DevelopmentalCollator, MemmapShardDataset
from dev_slm.memory import TokenIdEpisodicStore, build_training_memory_batch
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule


@dataclass(frozen=True)
class TrainConfig:
    arch: str = "m1"  # "m0", "m1", or "m2"
    tier: str = "2M"  # "2M" / "5M" / "10M" (or "M0-2M" etc.)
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
    ce_chunk_tokens: int = 4096
    r_train_min: int = 2
    r_train_max: int = 8
    mem_warmup_frac: float = 0.15
    mem_dropout: float = 0.50
    mem_k_tokens: int = 96
    mem_refresh_every: int = 2_000
    use_amp_bf16: bool = True
    ema_decay: float = 0.995
    log_every: int = 20
    eval_every: int = 200
    save_every: int = 0
    resume: bool = False
    print_progress: bool = False
    seed: int = 42


def build_model_from_tier(arch: str, tier: str) -> DenseBaselineLM | RecursiveSLM:
    arch_norm = arch.lower()
    if arch_norm == "m0":
        key = tier if tier in DENSE_BASELINES else f"M0-{tier}"
        if key not in DENSE_BASELINES:
            raise ValueError(f"Unknown M0 baseline tier: {tier}")
        return DenseBaselineLM(DENSE_BASELINES[key])
    if arch_norm == "m1":
        if tier not in RECURSIVE_TIERS:
            raise ValueError(f"Unknown M1 recursive tier: {tier}")
        return RecursiveSLM(replace(RECURSIVE_TIERS[tier], use_episodic_memory=False))
    if arch_norm == "m2":
        if tier not in RECURSIVE_TIERS:
            raise ValueError(f"Unknown M2 recursive tier: {tier}")
        return RecursiveSLM(replace(RECURSIVE_TIERS[tier], use_episodic_memory=True))
    raise ValueError(f"Unsupported arch '{arch}'; choose 'm0', 'm1', or 'm2'")


def train_loop(
    model: DenseBaselineLM | RecursiveSLM,
    train_dataset: MemmapShardDataset,
    collator: DevelopmentalCollator,
    cfg: TrainConfig,
    *,
    val_dataset: MemmapShardDataset | None = None,
    device: torch.device | str | None = None,
    out_dir: str | Path | None = None,
    episodic_store: TokenIdEpisodicStore | None = None,
    tokenizer: DevelopmentalTokenizer | None = None,
) -> dict[str, object]:
    """Run full-BPTT fp32-master / bf16-autocast training with Muon + AdamW, WSD, and CooldownEMA."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)  # Keep master weights strictly in fp32!

    optim = HybridMuonAdamW(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = WSDSchedule(total_steps=cfg.total_steps, warmup_steps=cfg.warmup_steps, decay_steps=cfg.decay_steps)
    ema = CooldownEMA(model, start_step=sched.decay_start_step, decay=cfg.ema_decay)

    amp_enabled = cfg.use_amp_bf16 and dev.type == "cuda"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    n_windows = len(train_dataset)
    if n_windows < 1:
        raise ValueError("train_dataset contains zero complete windows.")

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
    if cfg.resume and latest_ckpt_path is not None and latest_ckpt_path.exists():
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
            "device": str(dev),
            "inference_params": sum(p.numel() for p in model.inference_parameters()),
            "total_tokens_seen": total_tokens_seen,
            "elapsed_seconds": round(elapsed_total, 3),
            "gpu_hours": round(elapsed_total / 3600.0, 5),
            "avg_tok_per_sec": round(total_tokens_seen / max(1e-6, elapsed_total), 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "final_train_loss": history[-1]["loss"] if history else None,
            "val_loss": round(val_loss, 5) if val_loss is not None else None,
            "optim_param_counts": optim.param_counts,
            "history": history,
        }

    # If resuming inside Phase 1b for M2, ensure dense keys are refreshed before continuing.
    if (
        start_step > mem_warmup_steps
        and use_mem
        and isinstance(model, RecursiveSLM)
        and episodic_store is not None
        and tokenizer is not None
    ):
        model.refresh_store_dense_keys(episodic_store, device=dev, pad_id=tokenizer.pad_id)

    model.train()
    for step in range(start_step, cfg.total_steps):
        mult = sched.lr_multiplier(step)
        optim.set_lr_multiplier(mult)
        optim.zero_grad(set_to_none=True)

        # Periodic k_ep_index refresh during Phase 1b (after equal-budget plain-NTP warmup).
        if (
            use_mem
            and isinstance(model, RecursiveSLM)
            and episodic_store is not None
            and tokenizer is not None
            and step >= mem_warmup_steps
            and (step == mem_warmup_steps or (cfg.mem_refresh_every > 0 and step % cfg.mem_refresh_every == 0))
        ):
            model.refresh_store_dense_keys(episodic_store, device=dev, pad_id=tokenizer.pad_id)

        step_loss = 0.0
        sampled_r = rng.randint(cfg.r_train_min, cfg.r_train_max) if isinstance(model, RecursiveSLM) else 0
        mem_active_step = use_mem and step >= mem_warmup_steps and (rng.random() >= cfg.mem_dropout)
        # Anneal BM25 weight from 0.7 -> 0.5 across episodic-active training steps.
        ep_progress = max(0.0, float(step - mem_warmup_steps) / float(max(1, cfg.total_steps - mem_warmup_steps)))
        bm25_w = 0.7 - 0.2 * ep_progress

        for _ in range(cfg.grad_accum_steps):
            indices = [rng.randrange(n_windows) for _ in range(cfg.batch_size)]
            windows = [train_dataset[i] for i in indices]
            batch = collator.collate_batch(windows)

            mem_batch = None
            if mem_active_step and episodic_store is not None and tokenizer is not None:
                built = build_training_memory_batch(
                    batch.input_ids,
                    episodic_store,
                    tokenizer,
                    chunk_size=model.cfg.mem_chunk_size if isinstance(model, RecursiveSLM) else 64,
                    k_mem=cfg.mem_k_tokens,
                    prefix_len=batch.prefix_len,
                    bm25_weight=bm25_w,
                )
                mem_batch = built.to(dev) if built is not None else None

            inp = torch.from_numpy(batch.input_ids).to(dev, non_blocking=True)
            ntp_lbl = torch.from_numpy(batch.ntp_labels).to(dev, non_blocking=True)
            mtp_lbl = torch.from_numpy(batch.mtp_labels).to(dev, non_blocking=True)
            allow = (
                torch.from_numpy(batch.attention_allow_mask).to(dev, non_blocking=True)
                if batch.attention_allow_mask is not None
                else None
            )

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
                    )
                else:
                    loss, _ = model.compute_loss(
                        inp,
                        ntp_lbl,
                        mtp_lbl,
                        attention_allow_mask=allow,
                        mtp_weight=cfg.mtp_weight,
                        chunk_tokens=cfg.ce_chunk_tokens,
                    )
                scaled_loss = loss / float(cfg.grad_accum_steps)

            scaled_loss.backward()
            step_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)
            total_tokens_seen += int(inp.numel())

        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()
        ema.update(model, step=step)

        if step == 0 or (step + 1) % cfg.log_every == 0 or step == cfg.total_steps - 1:
            elapsed = max(1e-6, elapsed_offset + (perf_counter() - started))
            rec = {
                "step": float(step + 1),
                "loss": round(step_loss, 5),
                "lr": cfg.lr * mult,
                "tokens_seen": float(total_tokens_seen),
                "tok_per_sec": round(total_tokens_seen / elapsed, 1),
                "num_loops": float(sampled_r),
            }
            history.append(rec)
            if out_path is not None:
                _atomic_write_json(_build_summary(status="running"), out_path / "train_summary.json")
            if cfg.print_progress:
                rem_steps = cfg.total_steps - (step + 1)
                sec_per_step = elapsed / float(step + 1)
                eta_min = (rem_steps * sec_per_step) / 60.0
                print(
                    f"[{cfg.arch.upper()}-{cfg.tier} step {step + 1}/{cfg.total_steps}] "
                    f"loss={step_loss:.4f} lr={cfg.lr * mult:.2e} "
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

    ema.apply_to(model)

    val_loss: float | None = None
    if val_dataset is not None and len(val_dataset) > 0:
        model.eval()
        with torch.no_grad():
            n_val = min(len(val_dataset), max(1, cfg.batch_size))
            val_batch = collator.collate_batch([val_dataset[i] for i in range(n_val)], force_mode="causal_ntp")
            v_inp = torch.from_numpy(val_batch.input_ids).to(dev)
            v_ntp = torch.from_numpy(val_batch.ntp_labels).to(dev)
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
            with ctx:
                if isinstance(model, RecursiveSLM):
                    vl, _ = model.compute_loss(
                        v_inp, v_ntp, None, num_loops=cfg.r_train_max, mtp_weight=0.0, checkpoint_loops=False
                    )
                else:
                    vl, _ = model.compute_loss(v_inp, v_ntp, None, mtp_weight=0.0)
            val_loss = float(vl.item())

    summary = _build_summary(status="completed", val_loss=val_loss)

    if out_path is not None:
        _atomic_save(
            {"arch": cfg.arch, "tier": cfg.tier, "model_state_dict": model.state_dict(), "summary": summary},
            out_path / "checkpoint_final.pt",
        )
        _atomic_write_json(summary, out_path / "train_summary.json")

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train M0 dense or M1 recursive dev-slm on uint16 shards.")
    parser.add_argument("--shards-dir", type=Path, required=True, help="Directory with manifest.json & .bin shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & metrics")
    parser.add_argument("--arch", choices=("m0", "m1", "m2"), default="m1")
    parser.add_argument("--tier", default="2M")
    parser.add_argument("--store-dir", type=Path, default=None, help="Optional pre-populated episodic store dir for M2")
    parser.add_argument("--total-steps", type=int, default=1_000)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--decay-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mem-dropout", type=float, default=0.50)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--resume", action="store_true", help="Resume from out-dir/checkpoint_latest.pt if present")
    parser.add_argument("--print-progress", action="store_true", help="Print live step progress to stdout")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = json.loads((args.shards_dir / "manifest.json").read_text(encoding="utf-8"))
    tok = DevelopmentalTokenizer.load(args.shards_dir / manifest["extra"]["tokenizer"])
    train_ds = MemmapShardDataset([args.shards_dir / name for name in manifest["train_shards"]], window_len=1025)
    val_ds = MemmapShardDataset([args.shards_dir / name for name in manifest["val_shards"]], window_len=1025)
    collator = DevelopmentalCollator(
        seq_len=1024,
        reg_ids=tok.reg_ids,
        boundary_token_ids=tok.boundary_token_ids,
        seed=args.seed,
    )
    warmup = args.warmup_steps if args.warmup_steps is not None else min(400, max(1, args.total_steps // 20))
    decay = args.decay_steps if args.decay_steps is not None else max(1, int(round(args.total_steps * 0.20)))
    cfg = TrainConfig(
        arch=args.arch,
        tier=args.tier,
        total_steps=args.total_steps,
        warmup_steps=warmup,
        decay_steps=decay,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        mem_dropout=args.mem_dropout,
        log_every=args.log_every,
        save_every=args.save_every,
        resume=args.resume,
        print_progress=args.print_progress,
        seed=args.seed,
    )
    model = build_model_from_tier(cfg.arch, cfg.tier)
    store = TokenIdEpisodicStore.load(args.store_dir) if args.store_dir is not None else None
    summary = train_loop(
        model,
        train_ds,
        collator,
        cfg,
        val_dataset=val_ds,
        out_dir=args.out_dir,
        episodic_store=store,
        tokenizer=tok,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
