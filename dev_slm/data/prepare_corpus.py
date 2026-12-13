"""Offline developmental corpus preparation CLI: filter -> fit V=4096 BPE -> shard uint16."""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from dev_slm.config import VOCAB_SIZE
from dev_slm.data.leakage_filter import FilterStats, ZeroLeakageParaphraseFilter
from dev_slm.data.sharding import ShardWriter, write_manifest
from dev_slm.tokenizer import DevelopmentalTokenizer


def load_entailment_lab_word_corpus(seed: int = 42) -> list[str]:
    """Load forward-only word_prediction_corpus sentences across all 6 unmodified entailment-lab suites."""
    from entailment_lab import entailment, intraverbal, lrffc, reading, vpmts  # type: ignore[import-not-found]

    suites = (
        vpmts.build_vpmts_suite(seed=seed),
        vpmts.build_vpmts_sorting_suite(seed=seed),
        lrffc.build_lrffc_suite(seed=seed),
        intraverbal.build_intraverbal_suite(seed=seed),
        reading.build_reading_suite(seed=seed),
        entailment.build_entailment_suite(seed=seed),
    )
    sentences: list[str] = []
    for suite in suites:
        sentences.extend(suite.word_prediction_corpus)
    return sentences


def iter_local_text_files(paths: Sequence[str | Path]) -> Iterator[str]:
    """Yield non-empty paragraphs/lines from local UTF-8 text files."""
    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                cleaned = line.strip()
                if cleaned:
                    yield cleaned


def iter_hf_developmental_stream(
    *,
    target_tokens: int,
    seed: int = 42,
) -> Iterator[str]:
    """Stream ungated developmental English ordered simple -> complex from HuggingFace."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace streaming requires optional dependency `datasets`. "
            "Install with `pip install -e \".[data]\"`."
        ) from exc

    # Curriculum stages: TinyStories (40%) -> SimpleStories (30%) -> Simple Wiki / FineWeb-Edu (30%).
    # Estimate ~1.35 tokens/word -> allocate rough character budget per stage.
    est_chars_total = int(target_tokens * 4.5)
    stage_specs: tuple[tuple[str, str | None, str, str, float], ...] = (
        ("roneneldan/TinyStories", None, "train", "text", 0.40),
        ("SimpleStories/SimpleStories", None, "train", "story", 0.30),
        ("wikimedia/wikipedia", "20231101.simple", "train", "text", 0.15),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 0.15),
    )

    for repo_id, config_name, split, field, share in stage_specs:
        char_budget = max(10_000, int(est_chars_total * share))
        ds = (
            load_dataset(repo_id, config_name, split=split, streaming=True)
            if config_name is not None
            else load_dataset(repo_id, split=split, streaming=True)
        )
        ds = ds.shuffle(seed=seed, buffer_size=2_000)
        emitted_chars = 0
        for row in ds:
            text = str(row.get(field, "")).strip()
            if not text:
                continue
            yield text
            emitted_chars += len(text)
            if emitted_chars >= char_budget:
                break


def prepare_corpus_shards(
    *,
    external_docs: Iterable[str],
    word_corpus: Sequence[str],
    out_dir: str | Path,
    target_tokens: int = 50_000_000,
    vocab_size: int = VOCAB_SIZE,
    replay_ratio: float = 0.015,
    val_ratio: float = 0.02,
    tokenizer_sample_docs: int = 50_000,
    max_tokens_per_shard: int = 50_000_000,
    seed: int = 42,
    tokenizer: DevelopmentalTokenizer | None = None,
) -> Path:
    """Filter external docs, fit tokenizer strictly on filtered text, and write uint16 shards."""
    if not (0.0 <= replay_ratio < 0.5):
        raise ValueError("replay_ratio must be in [0.0, 0.5)")
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be in (0.0, 0.5)")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    leak_filter = ZeroLeakageParaphraseFilter()
    filter_stats = FilterStats()

    # Pass 1: filter external docs up to a bounded sample for tokenizer fit (streaming-friendly).
    filtered_head: list[str] = []
    doc_iter = iter(external_docs)
    for raw_doc in doc_iter:
        cleaned = leak_filter.filter_document(raw_doc, stats=filter_stats)
        if cleaned:
            filtered_head.append(cleaned)
            if len(filtered_head) >= tokenizer_sample_docs:
                break

    if tokenizer is None:
        tok_corpus = [*filtered_head, *word_corpus]
        tokenizer = DevelopmentalTokenizer.train(tok_corpus, vocab_size=vocab_size, min_frequency=2)
    tok_path = tokenizer.save(out / "tokenizer.json")

    # Pre-encode the forward-only word_prediction_corpus once for 1-2% explicit replay.
    encoded_replay: list[list[int]] = [
        tokenizer.encode(sent, add_eos=True) for sent in word_corpus if sent.strip()
    ]
    replay_cursor = 0
    if encoded_replay:
        rng.shuffle(encoded_replay)

    train_writer = ShardWriter(out, split="train", max_tokens_per_shard=max_tokens_per_shard)
    val_writer = ShardWriter(out, split="val", max_tokens_per_shard=max_tokens_per_shard)

    val_target = max(1, int(target_tokens * val_ratio))
    train_target = max(1, target_tokens - val_target)
    replay_tokens_emitted = 0

    def _emit_doc_tokens(tokens: list[int]) -> None:
        nonlocal replay_cursor, replay_tokens_emitted
        if not tokens:
            return
        # Route a small deterministic fraction to val until val_target is reached.
        if val_writer.total_tokens < val_target and rng.random() < val_ratio:
            val_writer.add_tokens(tokens)
            return
        train_writer.add_tokens(tokens)

        # Maintain exact 1-2% explicit word_prediction_corpus replay ratio in train shards.
        if encoded_replay and replay_ratio > 0.0:
            desired_replay = int(train_writer.total_tokens * replay_ratio)
            while replay_tokens_emitted < desired_replay and train_writer.total_tokens < train_target:
                if replay_cursor >= len(encoded_replay):
                    rng.shuffle(encoded_replay)
                    replay_cursor = 0
                rep = encoded_replay[replay_cursor]
                replay_cursor += 1
                train_writer.add_tokens(rep)
                replay_tokens_emitted += len(rep)

    # Emit already-filtered head docs first, then continue streaming remaining external docs.
    for doc in filtered_head:
        if train_writer.total_tokens >= train_target and val_writer.total_tokens >= val_target:
            break
        _emit_doc_tokens(tokenizer.encode(doc, add_eos=True))

    for raw_doc in doc_iter:
        if train_writer.total_tokens >= train_target and val_writer.total_tokens >= val_target:
            break
        cleaned = leak_filter.filter_document(raw_doc, stats=filter_stats)
        if cleaned:
            _emit_doc_tokens(tokenizer.encode(cleaned, add_eos=True))

    # Ensure val shard is non-empty even on very small test runs.
    if val_writer.total_tokens == 0 and encoded_replay:
        val_writer.add_tokens(encoded_replay[0])

    train_shards = train_writer.finalize()
    val_shards = val_writer.finalize()
    achieved_replay = replay_tokens_emitted / max(1, train_writer.total_tokens)
    return write_manifest(
        out,
        vocab_size=tokenizer.vocab_size,
        train_shards=train_shards,
        val_shards=val_shards,
        train_tokens=train_writer.total_tokens,
        val_tokens=val_writer.total_tokens,
        replay_ratio=round(achieved_replay, 4),
        filter_stats=filter_stats.to_dict(),
        extra={"tokenizer": tok_path.name, "seed": seed, "target_tokens": target_tokens},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare zero-leakage uint16 developmental training shards.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for tokenizer and .bin shards")
    parser.add_argument("--target-tokens", type=int, default=50_000_000, help="Target total train+val tokens")
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE, help="BPE vocabulary size (default: 4096)")
    parser.add_argument("--replay-ratio", type=float, default=0.015, help="entailment-lab corpus replay ratio (1-2%)")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation token fraction")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--local-files", nargs="*", default=(), help="Local UTF-8 text files to ingest")
    parser.add_argument("--use-hf", action="store_true", help="Stream ungated developmental corpora from HuggingFace")
    args = parser.parse_args(argv)

    def _source_stream() -> Iterator[str]:
        if args.local_files:
            yield from iter_local_text_files(args.local_files)
        if args.use_hf:
            yield from iter_hf_developmental_stream(target_tokens=args.target_tokens, seed=args.seed)

    if not args.local_files and not args.use_hf:
        parser.error("Provide --local-files and/or --use-hf.")

    word_corpus = load_entailment_lab_word_corpus(seed=args.seed)
    manifest = prepare_corpus_shards(
        external_docs=_source_stream(),
        word_corpus=word_corpus,
        out_dir=args.out_dir,
        target_tokens=args.target_tokens,
        vocab_size=args.vocab_size,
        replay_ratio=args.replay_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Wrote corpus manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
