"""Teacher-free Self-RHO-1 offline reference NLL scoring and token-frequency floor weighting.

Scientific purity:
- Uses ONLY our own from-scratch checkpoint (e.g. an earlier M0/M1/M2 checkpoint trained strictly
  on dev500m) as the static reference model L_ref. Zero external pretrained weights or teachers.
- Computes online excess loss (L_theta - L_ref) inside the training loss kernel so the selector
  tracks the live model's own learning frontier rather than going stale.
- Pins token-frequency floors >= 1.0 on all 10 relational symbols, all 52 ASCII letters, and core
  relational/task operators so high-frequency reasoning tokens are never down-weighted.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.tokenizer.pretokenizer import PROTECTED_RELATIONAL_SYMBOLS

NLL_QUANT_SCALE = 20.0  # 0.05 nat resolution across [0.0, 12.75] in uint8
NLL_MAX_QUANT = 255

PINNED_RELATIONAL_WORDS: tuple[str, ...] = (
    "bigger",
    "smaller",
    "faster",
    "slower",
    "older",
    "younger",
    "higher",
    "lower",
    "heavier",
    "lighter",
    "longer",
    "shorter",
    "warmer",
    "colder",
    "wider",
    "narrower",
    "opposite",
    "same",
    "means",
    "matches",
    "contains",
    "inside",
    "before",
    "after",
    "between",
    "more",
    "less",
    "uppercase",
    "lowercase",
    "letter",
    "not",
)


def quantize_nll_uint8(nll: np.ndarray) -> np.ndarray:
    """Quantize float NLL values in nats to uint8 (0.05 nat resolution, clipped to [0, 12.75])."""
    scaled = np.rint(np.clip(nll, 0.0, NLL_MAX_QUANT / NLL_QUANT_SCALE) * NLL_QUANT_SCALE)
    return scaled.astype(np.uint8)


def dequantize_nll_uint8(arr: np.ndarray) -> np.ndarray:
    """Dequantize uint8 reference NLL values back to float32 nats."""
    return arr.astype(np.float32) / np.float32(NLL_QUANT_SCALE)


def build_token_freq_floor_table(
    shard_paths: Iterable[str | Path],
    tokenizer: Any | None = None,
    *,
    vocab_size: int = 4096,
    min_floor: float = 0.25,
    max_floor: float = 1.50,
    alpha: float = 0.25,
    max_tokens_sample: int = 10_000_000,
) -> np.ndarray:
    """Build [V] float32 smoothed inverse-frequency content weight floor.

    Rare content tokens receive slightly higher weight floors (up to max_floor), common function
    words receive a soft floor (>= min_floor, never zero), and all 10 relational symbols, 52 ASCII
    letters, and core relational/task words are explicitly pinned to >= 1.0.
    """
    counts = np.ones((vocab_size,), dtype=np.float64)
    sampled = 0
    for p in shard_paths:
        mm = np.memmap(Path(p), dtype=np.uint16, mode="r")
        take = len(mm) if max_tokens_sample <= 0 else min(len(mm), max(0, max_tokens_sample - sampled))
        if take <= 0:
            break
        chunk = np.asarray(mm[:take], dtype=np.int64)
        valid = chunk[(chunk >= 0) & (chunk < vocab_size)]
        counts += np.bincount(valid, minlength=vocab_size)
        sampled += take

    probs = counts / counts.sum()
    median_prob = float(np.median(probs[probs > 0]))
    inv_ratio = (median_prob / np.maximum(probs, 1e-12)) ** alpha
    floor = np.clip(inv_ratio, min_floor, max_floor).astype(np.float32)

    # Pin special/control tokens (0..15) to 1.0 by default.
    floor[: min(16, vocab_size)] = np.maximum(floor[: min(16, vocab_size)], 1.0)

    if tokenizer is not None:
        pinned_ids: set[int] = set()
        for sym in PROTECTED_RELATIONAL_SYMBOLS:
            pinned_ids.update(tokenizer.encode(sym))
        for code in range(ord("A"), ord("Z") + 1):
            pinned_ids.update(tokenizer.encode(chr(code)))
            pinned_ids.update(tokenizer.encode(" " + chr(code)))
        for code in range(ord("a"), ord("z") + 1):
            pinned_ids.update(tokenizer.encode(chr(code)))
            pinned_ids.update(tokenizer.encode(" " + chr(code)))
        for word in PINNED_RELATIONAL_WORDS:
            pinned_ids.update(tokenizer.encode(word))
            pinned_ids.update(tokenizer.encode(" " + word))
        for tid in pinned_ids:
            if 0 <= tid < vocab_size:
                floor[tid] = max(float(floor[tid]), 1.0)

    return floor


class MemmapRefNllDataset:
    """Zero-copy uint8 memory-mapped reference NLL reader aligned 1:1 with MemmapShardDataset."""

    def __init__(self, ref_paths: Iterable[str | Path], window_len: int = 1025) -> None:
        if window_len < 2:
            raise ValueError("window_len must be >= 2")
        self.ref_paths = tuple(Path(p) for p in ref_paths)
        if not self.ref_paths:
            raise ValueError("Need at least one ref NLL path")
        self.window_len = window_len
        self._memmaps: list[np.memmap] = [np.memmap(p, dtype=np.uint8, mode="r") for p in self.ref_paths]
        self._windows_per_shard: list[int] = [len(mm) // window_len for mm in self._memmaps]
        self._cum_windows: list[int] = []
        running = 0
        for count in self._windows_per_shard:
            running += count
            self._cum_windows.append(running)

    def __len__(self) -> int:
        return self._cum_windows[-1] if self._cum_windows else 0

    def __getitem__(self, index: int) -> np.ndarray:
        total = len(self)
        if index < 0:
            index += total
        if not (0 <= index < total):
            raise IndexError(f"Window index {index} out of range [0, {total})")
        prev = 0
        for mm, cum in zip(self._memmaps, self._cum_windows, strict=True):
            if index < cum:
                local_idx = index - prev
                start = local_idx * self.window_len
                return dequantize_nll_uint8(np.array(mm[start : start + self.window_len], dtype=np.uint8))
            prev = cum
        raise IndexError(index)


def resolve_ref_nll_paths(
    shard_paths: Sequence[Path],
    ref_nll_dir: str | Path,
    *,
    expected_vocab_size: int | None = None,
) -> list[Path]:
    """Resolve matching <shard_stem>.ref_nll.u8 files and validate exact token-length & vocab parity."""
    base = Path(ref_nll_dir)
    meta_path = base / "ref_nll_meta.json"
    if expected_vocab_size is not None and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_v = meta.get("vocab_size")
        if meta_v is not None and int(meta_v) != int(expected_vocab_size):
            raise ValueError(
                f"Self-RHO ref_nll_dir {base} has vocab_size={meta_v}, "
                f"but training shards use vocab_size={expected_vocab_size} — regenerate ref_nll for the new tokenizer!"
            )

    paths: list[Path] = []
    for sp in shard_paths:
        cand = base / f"{sp.stem}.ref_nll.u8"
        if not cand.exists():
            raise FileNotFoundError(f"Missing reference NLL file {cand} for shard {sp.name}")
        # Each uint16 shard token (2 bytes) must align 1:1 with 1 uint8 ref NLL byte.
        shard_tokens = sp.stat().st_size // 2
        ref_tokens = cand.stat().st_size
        if ref_tokens != shard_tokens:
            raise ValueError(
                f"Self-RHO ref NLL token count mismatch for {sp.name}: "
                f"shard has {shard_tokens:,} tokens, but {cand.name} has {ref_tokens:,} bytes."
            )
        paths.append(cand)
    return paths


@torch.no_grad()
def score_shards_with_self_ref(
    model: torch.nn.Module,
    shard_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    seq_len: int = 1024,
    batch_size: int = 32,
    device: str | torch.device = "cuda",
    r_eval: int | None = None,
) -> list[Path]:
    """Score uint16 token shards with our own earlier checkpoint to produce aligned uint8 L_ref files.

    For each shard of length N, writes an N-byte uint8 file where entry j stores the quantized
    causal NLL of predicting token j from preceding tokens in its non-overlapping window.
    """
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    use_bf16 = dev.type == "cuda"
    window_len = seq_len + 1

    for sp in shard_paths:
        shard_path = Path(sp)
        mm = np.memmap(shard_path, dtype=np.uint16, mode="r")
        n_tok = len(mm)
        n_win = n_tok // window_len
        out_arr = np.zeros((n_tok,), dtype=np.uint8)

        for w_start in range(0, n_win, batch_size):
            w_end = min(n_win, w_start + batch_size)
            bsz = w_end - w_start
            chunk = np.empty((bsz, window_len), dtype=np.int64)
            for i, w_idx in enumerate(range(w_start, w_end)):
                s0 = w_idx * window_len
                chunk[i] = mm[s0 : s0 + window_len]

            inp = torch.from_numpy(chunk[:, :seq_len]).to(dev, non_blocking=True)
            tgt = torch.from_numpy(chunk[:, 1:window_len]).to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if hasattr(model, "forward_logits"):
                    if hasattr(model, "core"):
                        logits, _, _ = model.forward_logits(inp, num_loops=r_eval)
                    else:
                        logits, _ = model.forward_logits(inp)
                else:
                    logits = model(inp)
                nll = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    reduction="none",
                ).reshape(bsz, seq_len)

            nll_u8 = quantize_nll_uint8(nll.cpu().numpy())
            for i, w_idx in enumerate(range(w_start, w_end)):
                s0 = w_idx * window_len
                out_arr[s0 + 1 : s0 + window_len] = nll_u8[i]

        dst = out / f"{shard_path.stem}.ref_nll.u8"
        out_arr.tofile(dst)
        written.append(dst)
        print(f"[rho_weights] scored {shard_path.name} -> {dst.name} ({n_tok / 1e6:.1f}M tok)", flush=True)

    meta_vocab = getattr(getattr(model, "cfg", None), "vocab_size", None)
    meta_payload = {
        "vocab_size": int(meta_vocab) if meta_vocab is not None else None,
        "seq_len": int(seq_len),
        "shard_lengths": {Path(sp).stem: Path(sp).stat().st_size // 2 for sp in shard_paths},
    }
    (out / "ref_nll_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return written


def main(argv: Sequence[str] | None = None) -> None:
    """CLI to generate teacher-free Self-RHO-1 uint8 reference NLL files from a local checkpoint."""
    from dev_slm.eval.torch_backend import load_checkpoint_model

    parser = argparse.ArgumentParser(description="Score uint16 shards with a local from-scratch checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to local M0/M1/M2 checkpoint (.pt)")
    parser.add_argument("--shard-dir", required=True, help="Directory containing train_*.bin shards")
    parser.add_argument("--out-dir", required=True, help="Output directory for *.ref_nll.u8 files")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--r-eval", type=int, default=2, help="Loop count for fast reference scoring")
    args = parser.parse_args(argv)

    model, _ = load_checkpoint_model(args.checkpoint, device=args.device)
    shards = sorted(Path(args.shard_dir).glob("train_*.bin"))
    if not shards:
        raise FileNotFoundError(f"No train_*.bin shards found in {args.shard_dir}")
    written = score_shards_with_self_ref(
        model,
        shards,
        args.out_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=args.device,
        r_eval=args.r_eval,
    )
    print(f"Wrote {len(written)} Self-RHO reference NLL files to {args.out_dir}")


if __name__ == "__main__":
    main()
