"""Deterministic uint16 token shard writer and memory-mapped dataset reader."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np


class ShardWriter:
    """Writes token ID streams into fixed-size uint16 .bin shards."""

    def __init__(
        self,
        out_dir: str | Path,
        split: str = "train",
        max_tokens_per_shard: int = 50_000_000,
    ) -> None:
        if max_tokens_per_shard < 1:
            raise ValueError("max_tokens_per_shard must be >= 1")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.max_tokens_per_shard = max_tokens_per_shard

        self._buffer: list[int] = []
        self._shard_paths: list[Path] = []
        self._total_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def shard_paths(self) -> tuple[Path, ...]:
        return tuple(self._shard_paths)

    def add_tokens(self, tokens: Sequence[int]) -> None:
        if not tokens:
            return
        max_id = max(tokens)
        min_id = min(tokens)
        if min_id < 0 or max_id > 65535:
            raise ValueError(f"Token IDs must fit in uint16 [0, 65535], got [{min_id}, {max_id}]")
        self._buffer.extend(tokens)
        self._total_tokens += len(tokens)
        while len(self._buffer) >= self.max_tokens_per_shard:
            chunk = self._buffer[: self.max_tokens_per_shard]
            self._buffer = self._buffer[self.max_tokens_per_shard :]
            self._flush_chunk(chunk)

    def _flush_chunk(self, chunk: Sequence[int]) -> None:
        idx = len(self._shard_paths)
        path = self.out_dir / f"{self.split}_{idx:04d}.bin"
        arr = np.asarray(chunk, dtype=np.uint16)
        arr.tofile(path)
        self._shard_paths.append(path)

    def finalize(self) -> tuple[Path, ...]:
        if self._buffer:
            self._flush_chunk(self._buffer)
            self._buffer = []
        return tuple(self._shard_paths)


def write_manifest(
    out_dir: str | Path,
    *,
    vocab_size: int,
    train_shards: Sequence[Path],
    val_shards: Sequence[Path],
    train_tokens: int,
    val_tokens: int,
    replay_ratio: float,
    filter_stats: dict[str, int],
    extra: dict[str, object] | None = None,
) -> Path:
    """Persist auditable corpus/shard metadata alongside uint16 .bin files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "train_shards": [p.name for p in train_shards],
        "val_shards": [p.name for p in val_shards],
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "replay_ratio": replay_ratio,
        "leakage_filter": filter_stats,
    }
    if extra:
        payload["extra"] = extra
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


class MemmapShardDataset:
    """Zero-copy uint16 memory-mapped window reader over one or more token shards."""

    def __init__(self, shard_paths: Iterable[str | Path], window_len: int = 1025) -> None:
        if window_len < 2:
            raise ValueError("window_len must be >= 2")
        self.shard_paths = tuple(Path(p) for p in shard_paths)
        if not self.shard_paths:
            raise ValueError("Need at least one shard path")
        self.window_len = window_len
        self._memmaps: list[np.memmap] = [np.memmap(p, dtype=np.uint16, mode="r") for p in self.shard_paths]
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
                return np.array(mm[start : start + self.window_len], dtype=np.int64)
            prev = cum
        raise IndexError(index)
