"""Offline developmental corpus preparation CLI: filter -> fit V=4096 BPE -> shard uint16."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

from dev_slm.config import VOCAB_SIZE
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, FilterStats, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_qa import PlainEnglishQAConfig, PlainEnglishQAGenerator
from dev_slm.data.procedural_relations import ProceduralRelationalWorldGenerator, ProceduralWorldConfig
from dev_slm.data.sharding import ShardWriter, write_manifest
from dev_slm.tokenizer import DevelopmentalTokenizer

_WIKI_TABLE_LINE_RE = re.compile(r"^\s*(?:\{\||\|\}|\|\-|\||!).*$", re.MULTILINE)
_WIKI_FOOTER_RE = re.compile(
    r"\b(?:References|Other websites|External links|Related pages|Categories)\b.*$", re.DOTALL
)
_MOJIBAKE_MAP: tuple[tuple[str, str], ...] = (
    ("â€™", "'"),
    ("â€˜", "'"),
    ("â€œ", '"'),
    ("â€\x9d", '"'),
    ("â€”", "-"),
    ("â€“", "-"),
    ("â€¦", "..."),
    ("â€", '"'),
    ("\u00a0", " "),
)
# Normalize Unicode curly quotes, dashes, ellipsis, and zero-width characters to clean ASCII
# so contractions like "don’t" stay single-token apostrophes instead of 3-byte UTF-8 fallbacks.
_UNICODE_PUNCT_MAP: tuple[tuple[str, str], ...] = (
    ("\u2019", "'"),
    ("\u2018", "'"),
    ("\u2032", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2014", "-"),
    ("\u2013", "-"),
    ("\u2012", "-"),
    ("\u2212", "-"),
    ("\u2026", "..."),
    ("\u200b", ""),
    ("\ufeff", ""),
)


def clean_developmental_text(text: str, *, strip_wiki_markup: bool = False) -> str:
    """Fix UTF-8 mojibake, normalize Unicode quotes/dashes, and optionally strip MediaWiki markup."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    for bad, good in _MOJIBAKE_MAP:
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    for bad, good in _UNICODE_PUNCT_MAP:
        if bad in cleaned:
            cleaned = cleaned.replace(bad, good)
    if strip_wiki_markup:
        cleaned = _WIKI_TABLE_LINE_RE.sub(" ", cleaned)
        cleaned = _WIKI_FOOTER_RE.sub("", cleaned)
        if "||" in cleaned or "bgcolor=" in cleaned or "align=" in cleaned:
            return ""
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if strip_wiki_markup and len(cleaned) < 80:
        return ""
    return cleaned


def load_entailment_lab_word_corpus_grouped(seed: int = 42) -> tuple[list[str], list[tuple[str, str]]]:
    """Load word_prediction_corpus separated into safe topic-grouped docs and spaced held-out chain premises.

    - Reading, LRFFC, VP-MTS, Sorting, Intraverbal, and MET warm-up entailment sentences are
      grouped cleanly into coherent topic blocks.
    - Held-out entailment chain forward premises (53 chains) are returned individually tagged
      with their `chain_id` so the sharder can space same-chain premises by >1024 tokens,
      guaranteeing zero accidental multi-hop co-occurrence inside a single training window.
    """
    from entailment_lab import entailment, intraverbal, lrffc, reading, vpmts  # type: ignore[import-not-found]

    grouped_docs: list[str] = []

    def _chunk_sents(sents: Sequence[str], size: int = 8) -> None:
        buf = [s.strip() for s in sents if s.strip()]
        for i in range(0, len(buf), size):
            grouped_docs.append(" ".join(buf[i : i + size]))

    _chunk_sents(vpmts.build_vpmts_suite(seed=seed).word_prediction_corpus, size=8)
    _chunk_sents(vpmts.build_vpmts_sorting_suite(seed=seed).word_prediction_corpus, size=8)
    _chunk_sents(lrffc.build_lrffc_suite(seed=seed).word_prediction_corpus, size=8)
    _chunk_sents(intraverbal.build_intraverbal_suite(seed=seed).word_prediction_corpus, size=6)
    _chunk_sents(reading.build_reading_suite(seed=seed).word_prediction_corpus, size=6)

    en_suite = entailment.build_entailment_suite(seed=seed)
    met_by_chain: dict[str, list[str]] = {}
    held_out_premises: list[tuple[str, str]] = []
    for edge in en_suite.train_premises:
        sent = edge.to_sentence()
        if edge.chain_id in en_suite.met_warmup_chain_ids:
            met_by_chain.setdefault(edge.chain_id, []).append(sent)
        else:
            held_out_premises.append((edge.chain_id, sent))

    for sents in met_by_chain.values():
        grouped_docs.append(" ".join(sents))

    return grouped_docs, held_out_premises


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


def iter_hf_named_streams(
    *,
    seed: int = 42,
    tinystories_share: float = 0.15,
    simplestories_share: float = 0.20,
    simplewiki_share: float = 0.25,
    fineweb_share: float = 0.25,
) -> list[tuple[str, Iterator[str], float]]:
    """Open cleaned HuggingFace streaming iterators with target token shares (fixes 0% FineWeb bug)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace streaming requires optional dependency `datasets`. "
            "Install with `pip install -e \".[data]\"`."
        ) from exc

    specs: tuple[tuple[str, str, str | None, str, str, float, bool], ...] = (
        ("tinystories", "roneneldan/TinyStories", None, "train", "text", tinystories_share, False),
        ("simplestories", "SimpleStories/SimpleStories", None, "train", "story", simplestories_share, False),
        ("simplewiki", "wikimedia/wikipedia", "20231101.simple", "train", "text", simplewiki_share, True),
        ("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", fineweb_share, False),
    )

    streams: list[tuple[str, Iterator[str], float]] = []
    for name, repo_id, config_name, split, field, share, is_wiki in specs:
        if share <= 0.0:
            continue

        def _make_iter(
            _repo: str = repo_id,
            _cfg: str | None = config_name,
            _split: str = split,
            _field: str = field,
            _is_wiki: bool = is_wiki,
        ) -> Iterator[str]:
            ds = (
                load_dataset(_repo, _cfg, split=_split, streaming=True)
                if _cfg is not None
                else load_dataset(_repo, split=_split, streaming=True)
            )
            ds = ds.shuffle(seed=seed, buffer_size=2_000)
            for row in ds:
                raw = str(row.get(_field, ""))
                cleaned = clean_developmental_text(raw, strip_wiki_markup=_is_wiki)
                if cleaned:
                    yield cleaned

        streams.append((name, _make_iter(), share))
    return streams


def iter_hf_developmental_stream(
    *,
    target_tokens: int,
    seed: int = 42,
) -> Iterator[str]:
    """Legacy flat interleaved HuggingFace stream (prefer iter_hf_named_streams for exact token accounting)."""
    streams = iter_hf_named_streams(seed=seed)
    rng = random.Random(seed)
    active = [[name, it, share] for name, it, share in streams]
    est_chars_total = int(target_tokens * 5.0)
    emitted_chars = 0
    while active and emitted_chars < est_chars_total:
        weights = [float(item[2]) for item in active]
        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        try:
            text = next(active[idx][1])  # type: ignore[arg-type]
        except StopIteration:
            active.pop(idx)
            continue
        emitted_chars += len(text)
        yield text


def prepare_corpus_shards(
    *,
    external_docs: Iterable[str] | None = None,
    weighted_streams: Sequence[tuple[str, Iterable[str], float]] | None = None,
    word_corpus: Sequence[str] = (),
    grouped_replay_docs: Sequence[str] | None = None,
    held_out_chain_premises: Sequence[tuple[str, str]] | None = None,
    out_dir: str | Path,
    target_tokens: int = 50_000_000,
    vocab_size: int = VOCAB_SIZE,
    replay_ratio: float = 0.015,
    procedural_ratio: float = 0.0,
    procedural_cfg: ProceduralWorldConfig | None = None,
    plain_qa_ratio: float = 0.0,
    plain_qa_cfg: PlainEnglishQAConfig | None = None,
    min_chain_spacing_tokens: int = 1536,
    val_ratio: float = 0.02,
    tokenizer_sample_docs: int = 50_000,
    max_tokens_per_shard: int = 50_000_000,
    seed: int = 42,
    tokenizer: DevelopmentalTokenizer | None = None,
) -> Path:
    """Filter external docs/streams with exact token-counted mixing, fit/reuse BPE, and write uint16 shards."""
    if external_docs is None and not weighted_streams and procedural_ratio <= 0.0 and plain_qa_ratio <= 0.0:
        raise ValueError("Provide external_docs, weighted_streams, procedural_ratio > 0, and/or plain_qa_ratio > 0.")
    if not (0.0 <= replay_ratio < 0.5):
        raise ValueError("replay_ratio must be in [0.0, 0.5)")
    if not (0.0 <= procedural_ratio < 1.0):
        raise ValueError("procedural_ratio must be in [0.0, 1.0)")
    if not (0.0 <= plain_qa_ratio < 1.0):
        raise ValueError("plain_qa_ratio must be in [0.0, 1.0)")
    if not (0.0 < val_ratio < 0.5):
        raise ValueError("val_ratio must be in (0.0, 0.5)")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    leak_filter = ZeroLeakageParaphraseFilter()
    filter_stats = FilterStats()

    # Build normalized list of (source_name, iterator, target_share) for exact token-deficit interleaving.
    stream_entries: list[tuple[str, Iterator[str], float]] = []
    if weighted_streams:
        for name, iterable, weight in weighted_streams:
            if weight > 0.0:
                stream_entries.append((name, iter(iterable), float(weight)))
    if external_docs is not None:
        ext_weight = max(0.05, 1.0 - sum(w for _, _, w in stream_entries) - procedural_ratio - plain_qa_ratio)
        stream_entries.append(("external", iter(external_docs), ext_weight))
    if procedural_ratio > 0.0:
        eff_proc_cfg = procedural_cfg if procedural_cfg is not None else ProceduralWorldConfig(seed=seed)
        proc_gen = ProceduralRelationalWorldGenerator(eff_proc_cfg)
        stream_entries.append(("procedural_worlds", iter(proc_gen.iter_docs()), procedural_ratio))
    if plain_qa_ratio > 0.0:
        eff_qa_cfg = plain_qa_cfg if plain_qa_cfg is not None else PlainEnglishQAConfig(seed=seed + 500)
        qa_gen = PlainEnglishQAGenerator(eff_qa_cfg)
        stream_entries.append(("plain_english_qa", iter(qa_gen.iter_docs()), plain_qa_ratio))

    total_w = sum(w for _, _, w in stream_entries)
    if total_w <= 0.0:
        raise ValueError("Total stream weight must be > 0.")
    active_streams: list[list[object]] = [
        [name, it, w / total_w] for name, it, w in stream_entries
    ]
    source_tokens: dict[str, int] = {name: 0 for name, _, _ in stream_entries}
    buffered_head: list[tuple[str, str]] = []

    # Pass 1: if fitting a new tokenizer, sample balanced cleaned docs across all active streams.
    if tokenizer is None:
        head_target = tokenizer_sample_docs
        while len(buffered_head) < head_target and active_streams:
            # Round-robin weighted sampling so tokenizer sees all domains (not just TinyStories).
            weights = [float(s[2]) for s in active_streams]
            s_idx = rng.choices(range(len(active_streams)), weights=weights, k=1)[0]
            s_name = str(active_streams[s_idx][0])
            s_it: Iterator[str] = active_streams[s_idx][1]  # type: ignore[assignment]
            try:
                raw_doc = next(s_it)
            except StopIteration:
                active_streams.pop(s_idx)
                continue
            if s_name in ("procedural_worlds", "plain_english_qa"):
                cleaned = raw_doc if leak_filter.is_safe_document(raw_doc) else ""
            else:
                cleaned = leak_filter.filter_document(clean_developmental_text(raw_doc), stats=filter_stats)
            if cleaned:
                buffered_head.append((s_name, cleaned))
        tok_corpus = [doc for _, doc in buffered_head]
        if word_corpus:
            tok_corpus.extend(word_corpus)
        elif grouped_replay_docs:
            tok_corpus.extend(grouped_replay_docs)
        tokenizer = DevelopmentalTokenizer.train(tok_corpus, vocab_size=vocab_size, min_frequency=2)

    tok_path = tokenizer.save(out / "tokenizer.json")

    # Prepare replay items:
    # - Safe topic-grouped docs (Reading/LRFFC/VP-MTS/Intraverbal/MET) can appear freely.
    # - Held-out entailment chain premises carry their chain_id and are strictly spaced >1024 tokens apart.
    encoded_grouped: list[tuple[str | None, list[int]]] = []
    if grouped_replay_docs is not None or held_out_chain_premises is not None:
        for doc in grouped_replay_docs or ():
            if doc.strip():
                encoded_grouped.append((None, tokenizer.encode(doc, add_eos=True)))
        # Held-out forward premises are short (~7 tok vs ~80-100 tok grouped docs); repeat 3x per
        # replay cycle (still strictly spaced by min_chain_spacing_tokens) so they aren't starved 10:1.
        for chain_id, sent in held_out_chain_premises or ():
            if sent.strip():
                enc = tokenizer.encode(sent, add_eos=True)
                for _ in range(3):
                    encoded_grouped.append((chain_id, enc))
    else:
        # Backward-compatible flat word_corpus: detect held-out chain sentences automatically for spacing.
        node_to_chain: dict[tuple[str, str], str] = {}
        for ch in HELD_OUT_CHAIN_SPECS:
            for idx in range(len(ch.nodes) - 1):
                node_to_chain[(ch.nodes[idx].lower(), ch.nodes[idx + 1].lower())] = ch.chain_id
        for sent in word_corpus:
            if not sent.strip():
                continue
            low = sent.lower()
            matched_cid: str | None = None
            for (a, b), cid in node_to_chain.items():
                if a in low and b in low:
                    matched_cid = cid
                    break
            encoded_grouped.append((matched_cid, tokenizer.encode(sent, add_eos=True)))

    if encoded_grouped:
        rng.shuffle(encoded_grouped)
    replay_cursor = 0
    last_chain_token_pos: dict[str, int] = {}

    train_writer = ShardWriter(out, split="train", max_tokens_per_shard=max_tokens_per_shard)
    val_writer = ShardWriter(out, split="val", max_tokens_per_shard=max_tokens_per_shard)

    val_target = max(1, int(target_tokens * val_ratio))
    train_target = max(1, target_tokens - val_target)
    replay_tokens_emitted = 0

    def _next_spaced_replay() -> list[int] | None:
        nonlocal replay_cursor
        if not encoded_grouped:
            return None
        n_rep = len(encoded_grouped)
        cur_pos = train_writer.total_tokens
        for _ in range(n_rep):
            if replay_cursor >= n_rep:
                rng.shuffle(encoded_grouped)
                replay_cursor = 0
            cid, toks = encoded_grouped[replay_cursor]
            replay_cursor += 1
            if cid is not None and (cur_pos - last_chain_token_pos.get(cid, -10**9)) < min_chain_spacing_tokens:
                continue
            if cid is not None:
                last_chain_token_pos[cid] = cur_pos
            return toks
        return None

    def _emit_doc_tokens(source_name: str, tokens: list[int]) -> None:
        nonlocal replay_tokens_emitted
        if not tokens:
            return
        if val_writer.total_tokens < val_target and (
            train_writer.total_tokens >= train_target or rng.random() < val_ratio
        ):
            val_writer.add_tokens(tokens)
            return
        if train_writer.total_tokens >= train_target:
            return
        train_writer.add_tokens(tokens)
        source_tokens[source_name] = source_tokens.get(source_name, 0) + len(tokens)

        # Maintain exact 1-2% explicit word_prediction_corpus replay ratio in train shards.
        if encoded_grouped and replay_ratio > 0.0:
            desired_replay = int(train_writer.total_tokens * replay_ratio)
            while replay_tokens_emitted < desired_replay and train_writer.total_tokens < train_target:
                rep = _next_spaced_replay()
                if rep is None:
                    break
                train_writer.add_tokens(rep)
                replay_tokens_emitted += len(rep)

    # Emit already-filtered head docs first.
    for s_name, doc in buffered_head:
        if train_writer.total_tokens >= train_target and val_writer.total_tokens >= val_target:
            break
        _emit_doc_tokens(s_name, tokenizer.encode(doc, add_eos=True))

    # Exact token-deficit scheduling across all active streams: always pull from the source
    # farthest below its target token proportion so zero sources are starved.
    next_log_tok = 25_000_000
    while active_streams and (train_writer.total_tokens < train_target or val_writer.total_tokens < val_target):
        if train_writer.total_tokens >= next_log_tok:
            tot_t = max(1, train_writer.total_tokens)
            shares_str = " ".join(f"{k}={v / tot_t:.2%}" for k, v in source_tokens.items())
            print(
                f"[prepare_corpus] train={tot_t / 1e6:.1f}M/{train_target / 1e6:.1f}M "
                f"val={val_writer.total_tokens / 1e6:.2f}M ({shares_str})",
                flush=True,
            )
            next_log_tok += 25_000_000
        total_non_replay = max(1, sum(source_tokens.values()))
        # Renormalize target shares over still-active streams.
        act_w_sum = sum(float(s[2]) for s in active_streams)
        best_idx = 0
        best_deficit = -1e9
        for i, s_entry in enumerate(active_streams):
            s_name = str(s_entry[0])
            target_share = float(s_entry[2]) / max(1e-9, act_w_sum)
            actual_share = source_tokens.get(s_name, 0) / float(total_non_replay)
            deficit = target_share - actual_share
            if deficit > best_deficit:
                best_deficit = deficit
                best_idx = i

        s_name = str(active_streams[best_idx][0])
        s_it = active_streams[best_idx][1]  # type: ignore[assignment]
        try:
            raw_doc = next(s_it)  # type: ignore[arg-type]
        except StopIteration:
            active_streams.pop(best_idx)
            continue

        if s_name in ("procedural_worlds", "plain_english_qa"):
            cleaned = raw_doc if leak_filter.is_safe_document(raw_doc) else ""
        else:
            cleaned = leak_filter.filter_document(clean_developmental_text(raw_doc), stats=filter_stats)
        if cleaned:
            _emit_doc_tokens(s_name, tokenizer.encode(cleaned, add_eos=True))

    # Ensure val shard is non-empty even on very small test runs.
    if val_writer.total_tokens == 0 and encoded_grouped:
        val_writer.add_tokens(encoded_grouped[0][1])

    train_shards = train_writer.finalize()
    val_shards = val_writer.finalize()
    achieved_replay = replay_tokens_emitted / max(1, train_writer.total_tokens)
    total_train_toks = max(1, train_writer.total_tokens)
    achieved_source_shares = {k: round(v / total_train_toks, 4) for k, v in source_tokens.items()}
    return write_manifest(
        out,
        vocab_size=tokenizer.vocab_size,
        train_shards=train_shards,
        val_shards=val_shards,
        train_tokens=train_writer.total_tokens,
        val_tokens=val_writer.total_tokens,
        replay_ratio=round(achieved_replay, 4),
        filter_stats=filter_stats.to_dict(),
        extra={
            "tokenizer": tok_path.name,
            "seed": seed,
            "target_tokens": target_tokens,
            "procedural_ratio": procedural_ratio,
            "plain_qa_ratio": plain_qa_ratio,
            "min_chain_spacing_tokens": min_chain_spacing_tokens,
            "source_tokens": source_tokens,
            "source_shares": achieved_source_shares,
        },
    )


WSD_CURRICULUM_PRESETS: dict[str, dict[str, float]] = {
    # Phase A (20%): Grammar & clean developmental English foundation (light procedural, easy derivations).
    "phase_a": {
        "token_frac": 0.20,
        "tinystories_share": 0.35,
        "simplestories_share": 0.35,
        "simplewiki_share": 0.20,
        "fineweb_share": 0.05,
        "procedural_ratio": 0.05,
        "replay_ratio": 0.010,
        "latent_hop_prob": 0.20,
        "multi_turn_prob": 0.20,
    },
    # Phase B (60%): Broad world knowledge + episodic memory + balanced multi-hop reasoning core.
    "phase_b": {
        "token_frac": 0.60,
        "tinystories_share": 0.10,
        "simplestories_share": 0.20,
        "simplewiki_share": 0.25,
        "fineweb_share": 0.27,
        "procedural_ratio": 0.18,
        "replay_ratio": 0.015,
        "latent_hop_prob": 0.45,
        "multi_turn_prob": 0.40,
    },
    # Phase C (20%): High-signal WSD cooldown / annealing (heavy latent hops, multi-turn Q&A, WPC).
    "phase_c": {
        "token_frac": 0.20,
        "tinystories_share": 0.05,
        "simplestories_share": 0.10,
        "simplewiki_share": 0.22,
        "fineweb_share": 0.28,
        "procedural_ratio": 0.35,
        "replay_ratio": 0.025,
        "latent_hop_prob": 0.65,
        "multi_turn_prob": 0.55,
    },
}


def prepare_wsd_curriculum_shards(
    *,
    stream_factory: Callable[[str, int, dict[str, float]], Sequence[tuple[str, Iterable[str], float]]],
    word_corpus: Sequence[str] = (),
    grouped_replay_docs: Sequence[str] | None = None,
    held_out_chain_premises: Sequence[tuple[str, str]] | None = None,
    out_dir: str | Path,
    target_tokens: int = 500_000_000,
    vocab_size: int = VOCAB_SIZE,
    min_chain_spacing_tokens: int = 1536,
    val_ratio: float = 0.02,
    tokenizer_sample_docs: int = 50_000,
    max_tokens_per_shard: int = 50_000_000,
    seed: int = 42,
    tokenizer: DevelopmentalTokenizer | None = None,
) -> Path:
    """Build 3 WSD-aligned developmental shard dirs (phase_a, phase_b, phase_c) sharing ONE tokenizer."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    phase_order = ("phase_a", "phase_b", "phase_c")

    # Fit ONE shared tokenizer on the balanced Phase B domain mix + WPC so all 3 stages share exact IDs.
    shared_tok = tokenizer
    if shared_tok is None:
        rng = random.Random(seed)
        leak_filter = ZeroLeakageParaphraseFilter()
        b_preset = WSD_CURRICULUM_PRESETS["phase_b"]
        b_streams = list(stream_factory("tokenizer_fit", seed, b_preset))
        proc_gen = ProceduralRelationalWorldGenerator(
            ProceduralWorldConfig(
                seed=seed,
                latent_hop_prob=b_preset["latent_hop_prob"],
                multi_turn_prob=b_preset["multi_turn_prob"],
            )
        )
        b_streams.append(("procedural_worlds", proc_gen.iter_docs(), b_preset["procedural_ratio"]))
        active: list[list[object]] = [[name, iter(it), float(w)] for name, it, w in b_streams if w > 0.0]
        tok_docs: list[str] = []
        while len(tok_docs) < tokenizer_sample_docs and active:
            weights = [float(s[2]) for s in active]
            s_idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
            s_name = str(active[s_idx][0])
            s_it: Iterator[str] = active[s_idx][1]  # type: ignore[assignment]
            try:
                raw_doc = next(s_it)
            except StopIteration:
                active.pop(s_idx)
                continue
            if s_name == "procedural_worlds":
                cleaned = raw_doc if leak_filter.is_safe_document(raw_doc) else ""
            else:
                cleaned = leak_filter.filter_document(clean_developmental_text(raw_doc))
            if cleaned:
                tok_docs.append(cleaned)
        if word_corpus:
            tok_docs.extend(word_corpus)
        elif grouped_replay_docs:
            tok_docs.extend(grouped_replay_docs)
        shared_tok = DevelopmentalTokenizer.train(tok_docs, vocab_size=vocab_size, min_frequency=2)

    tok_path = shared_tok.save(out / "tokenizer.json")
    stage_manifests: dict[str, str] = {}
    stage_tokens: dict[str, dict[str, int]] = {}

    for idx, phase_name in enumerate(phase_order):
        preset = WSD_CURRICULUM_PRESETS[phase_name]
        stage_seed = seed + idx * 1_000
        stage_target = max(1, int(round(target_tokens * preset["token_frac"])))
        stage_dir = out / phase_name
        print(
            f"[prepare_corpus] === Building {phase_name} ({stage_target / 1e6:.1f}M tok, "
            f"procedural={preset['procedural_ratio']:.0%}, replay={preset['replay_ratio']:.1%}) ===",
            flush=True,
        )
        weighted = stream_factory(phase_name, stage_seed, preset)
        proc_cfg = ProceduralWorldConfig(
            seed=stage_seed,
            latent_hop_prob=preset["latent_hop_prob"],
            multi_turn_prob=preset["multi_turn_prob"],
        )
        m_path = prepare_corpus_shards(
            weighted_streams=weighted,
            word_corpus=word_corpus,
            grouped_replay_docs=grouped_replay_docs,
            held_out_chain_premises=held_out_chain_premises,
            out_dir=stage_dir,
            target_tokens=stage_target,
            vocab_size=shared_tok.vocab_size,
            replay_ratio=preset["replay_ratio"],
            procedural_ratio=preset["procedural_ratio"],
            procedural_cfg=proc_cfg,
            min_chain_spacing_tokens=min_chain_spacing_tokens,
            val_ratio=val_ratio,
            max_tokens_per_shard=max_tokens_per_shard,
            seed=stage_seed,
            tokenizer=shared_tok,
        )
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        stage_manifests[phase_name] = phase_name
        stage_tokens[phase_name] = {
            "train_tokens": int(m_data["train_tokens"]),
            "val_tokens": int(m_data["val_tokens"]),
        }

    curriculum_payload = {
        "schema_version": "dev-slm-wsd-curriculum-v1",
        "vocab_size": shared_tok.vocab_size,
        "tokenizer": tok_path.name,
        "target_tokens": target_tokens,
        "seed": seed,
        "phase_a_frac": WSD_CURRICULUM_PRESETS["phase_a"]["token_frac"],
        "phase_c_frac": WSD_CURRICULUM_PRESETS["phase_c"]["token_frac"],
        "stages": stage_manifests,
        "stage_tokens": stage_tokens,
    }
    curr_path = out / "curriculum_manifest.json"
    curr_path.write_text(json.dumps(curriculum_payload, indent=2), encoding="utf-8")
    return curr_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare zero-leakage uint16 developmental training shards.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for tokenizer and .bin shards")
    parser.add_argument("--target-tokens", type=int, default=50_000_000, help="Target total train+val tokens")
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE, help="BPE vocabulary size (default: 4096)")
    parser.add_argument("--tokenizer-path", type=Path, default=None, help="Reuse an existing tokenizer.json")
    parser.add_argument("--replay-ratio", type=float, default=0.015, help="entailment-lab corpus replay ratio (1-2%)")
    parser.add_argument("--procedural-ratio", type=float, default=0.15, help="PFN procedural relational worlds share")
    parser.add_argument("--plain-qa-ratio", type=float, default=0.0, help="Plain-English Reading Comp & Q&A share")
    parser.add_argument("--tinystories-share", type=float, default=0.15, help="TinyStories target token share")
    parser.add_argument("--simplestories-share", type=float, default=0.20, help="SimpleStories target token share")
    parser.add_argument("--simplewiki-share", type=float, default=0.25, help="Clean SimpleWiki target token share")
    parser.add_argument("--fineweb-share", type=float, default=0.25, help="FineWeb-Edu target token share")
    parser.add_argument("--val-ratio", type=float, default=0.02, help="Validation token fraction")
    parser.add_argument("--min-chain-spacing", type=int, default=1536, help="Min tokens between same held-out chain")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--local-files", nargs="*", default=(), help="Local UTF-8 text files to ingest")
    parser.add_argument("--use-hf", action="store_true", help="Stream ungated developmental corpora from HuggingFace")
    parser.add_argument(
        "--build-wsd-curriculum",
        action="store_true",
        help="Build 3 WSD-aligned stage dirs (phase_a grammar -> phase_b balanced -> phase_c cooldown) sharing 1 BPE",
    )
    args = parser.parse_args(argv)

    if not args.local_files and not args.use_hf and args.procedural_ratio <= 0.0 and args.plain_qa_ratio <= 0.0:
        parser.error("Provide --local-files, --use-hf, --procedural-ratio > 0, and/or --plain-qa-ratio > 0.")

    tok = DevelopmentalTokenizer.load(args.tokenizer_path) if args.tokenizer_path is not None else None
    grouped_docs, held_out_premises = load_entailment_lab_word_corpus_grouped(seed=args.seed)

    if args.build_wsd_curriculum:

        def _stage_streams(
            _stage_name: str, stage_seed: int, preset: dict[str, float]
        ) -> list[tuple[str, Iterable[str], float]]:
            out_s: list[tuple[str, Iterable[str], float]] = []
            if args.local_files:
                out_s.append(("local_files", iter_local_text_files(args.local_files), 1.0 - preset["procedural_ratio"]))
            if args.use_hf:
                out_s.extend(
                    iter_hf_named_streams(
                        seed=stage_seed,
                        tinystories_share=preset["tinystories_share"],
                        simplestories_share=preset["simplestories_share"],
                        simplewiki_share=preset["simplewiki_share"],
                        fineweb_share=preset["fineweb_share"],
                    )
                )
            return out_s

        curr_manifest = prepare_wsd_curriculum_shards(
            stream_factory=_stage_streams,
            grouped_replay_docs=grouped_docs,
            held_out_chain_premises=held_out_premises,
            out_dir=args.out_dir,
            target_tokens=args.target_tokens,
            vocab_size=args.vocab_size,
            min_chain_spacing_tokens=args.min_chain_spacing,
            val_ratio=args.val_ratio,
            seed=args.seed,
            tokenizer=tok,
        )
        print(f"Wrote WSD 3-stage curriculum manifest: {curr_manifest}")
        return 0

    weighted: list[tuple[str, Iterable[str], float]] = []
    if args.local_files:
        weighted.append(("local_files", iter_local_text_files(args.local_files), 1.0))
    if args.use_hf:
        weighted.extend(
            iter_hf_named_streams(
                seed=args.seed,
                tinystories_share=args.tinystories_share,
                simplestories_share=args.simplestories_share,
                simplewiki_share=args.simplewiki_share,
                fineweb_share=args.fineweb_share,
            )
        )

    manifest = prepare_corpus_shards(
        weighted_streams=weighted or None,
        grouped_replay_docs=grouped_docs,
        held_out_chain_premises=held_out_premises,
        out_dir=args.out_dir,
        target_tokens=args.target_tokens,
        vocab_size=args.vocab_size,
        replay_ratio=args.replay_ratio,
        procedural_ratio=args.procedural_ratio,
        plain_qa_ratio=args.plain_qa_ratio,
        min_chain_spacing_tokens=args.min_chain_spacing,
        val_ratio=args.val_ratio,
        seed=args.seed,
        tokenizer=tok,
    )
    print(f"Wrote corpus manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
