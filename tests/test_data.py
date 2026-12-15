"""Tests for 53-chain zero-leakage filter, uint16 sharding, and Causal NTP / Prefix-LM collation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dev_slm.data import (
    DEFAULT_FIM_SENTINEL_ID,
    HELD_OUT_CHAIN_SPECS,
    IGNORE_INDEX,
    DevelopmentalCollator,
    FilterStats,
    MemmapShardDataset,
    PlainEnglishQAConfig,
    PlainEnglishQAGenerator,
    ProceduralRelationalWorldGenerator,
    ShardWriter,
    ZeroLeakageParaphraseFilter,
    build_prefix_lm_allow_mask,
    build_token_freq_floor_table,
    clean_developmental_text,
    collect_entailment_lab_banned_words,
    dequantize_nll_uint8,
    load_held_out_chains,
    prepare_corpus_shards,
    prepare_wsd_curriculum_shards,
    quantize_nll_uint8,
    resolve_ref_nll_paths,
)
from dev_slm.data.collator import _shuffle_prefix_sentences


def test_held_out_chain_snapshot_has_exact_53_chains_and_matches_live_benchmark() -> None:
    assert len(HELD_OUT_CHAIN_SPECS) == 53
    live = load_held_out_chains()
    assert len(live) == 53
    assert [(c.chain_id, c.frame, c.inverse_rel, c.nodes) for c in live] == [
        (c.chain_id, c.frame, c.inverse_rel, c.nodes) for c in HELD_OUT_CHAIN_SPECS
    ]


@pytest.mark.parametrize(
    ("sentence", "expected_prefix"),
    [
        # Combinatorial |i-j| >= 2 pairs
        ("The giant bear ran past a little fox.", "combinatorial:size_predator"),
        ("We met on monday and again on wednesday.", "combinatorial:temp_weekdays"),
        ("She felt happy and very glad today.", "combinatorial:opp_mood"),
        ("In math != means contrary to equal.", "combinatorial:coord_sym_opp"),
        ("A park often has a green leaf on the ground.", "combinatorial:hier_grove"),
        # Mutual inverse (B ... inv_cue ... A) paraphrases
        ("A wolf is smaller than a bear.", "mutual_inverse:size_predator"),
        ("A fox is < a wolf in size.", "mutual_inverse:size_predator"),
        ("Tuesday always comes after Monday.", "mutual_inverse:temp_weekdays"),
        ("The leaf grows inside the tree.", "mutual_inverse:hier_grove"),
        ("Sad is the opposite of happy.", "mutual_inverse:opp_mood"),
        ("Rabbit means the same as bunny.", "mutual_inverse:coord_rabbit"),
        ("Greater equals bigger in math.", "mutual_inverse:coord_sym_gt"),
    ],
)
def test_leakage_filter_catches_combinatorial_and_mutual_inverse_leaks(
    sentence: str, expected_prefix: str
) -> None:
    filt = ZeroLeakageParaphraseFilter()
    reason = filt.check_sentence(sentence)
    assert reason == expected_prefix


@pytest.mark.parametrize(
    "sentence",
    [
        "A cat slept quietly on the warm rug.",
        "The bear walked through the snowy woods alone.",
        "Bear is bigger than wolf in the storybook.",  # forward adjacent order, not inverse
        "Monday comes before Tuesday every week.",  # forward adjacent order
        "The child drank cold water after running.",
    ],
)
def test_leakage_filter_retains_clean_and_forward_only_sentences(sentence: str) -> None:
    filt = ZeroLeakageParaphraseFilter()
    assert filt.check_sentence(sentence) is None


def test_filter_document_removes_only_leaking_sentences_and_tracks_stats() -> None:
    filt = ZeroLeakageParaphraseFilter()
    doc = "The sun rose early. A fox is smaller than a wolf. The children played happily."
    stats = FilterStats()
    cleaned = filt.filter_document(doc, stats=stats)
    assert cleaned == "The sun rose early. The children played happily."
    assert stats.total_sentences == 3
    assert stats.retained_sentences == 2
    assert stats.dropped_mutual_inverse == 1
    assert stats.dropped_combinatorial == 0


def test_filter_document_preserves_newlines_and_paragraphs() -> None:
    filt = ZeroLeakageParaphraseFilter()
    doc = (
        "The sun rose early.\n"
        "A fox is smaller than a wolf.\n\n"
        "The children played happily.\n"
        "Little birds sang loudly."
    )
    cleaned = filt.filter_document(doc)
    assert cleaned == "The sun rose early.\n\nThe children played happily.\nLittle birds sang loudly."
    assert "\n" in cleaned


def test_clean_developmental_text_normalizes_unicode_quotes_and_dashes() -> None:
    raw = "“Don’t go—it’s ‘too’ dark…”\r\nNext line."
    cleaned = clean_developmental_text(raw)
    assert cleaned == "\"Don't go-it's 'too' dark...\"\nNext line."


def test_shard_writer_and_memmap_roundtrip(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path, split="train", max_tokens_per_shard=100)
    tokens = list(range(250))
    writer.add_tokens(tokens)
    shards = writer.finalize()
    assert len(shards) == 3
    assert writer.total_tokens == 250

    ds = MemmapShardDataset(shards, window_len=25)
    assert len(ds) == 10
    assert ds[0].tolist() == list(range(25))
    assert ds[4].tolist() == list(range(100, 125))


def test_causal_ntp_collator_inserts_reg_and_masks_reg_targets() -> None:
    seq_len = 64
    reg_ids = (3, 4, 5, 6)
    period_id = 50
    raw = np.arange(100, 100 + seq_len + 1, dtype=np.int64)
    raw[[12, 26, 40]] = period_id

    collator = DevelopmentalCollator(
        seq_len=seq_len,
        reg_ids=reg_ids,
        boundary_token_ids=(period_id,),
        mtp_k=4,
        min_reg_insertions=2,
        max_reg_insertions=3,
        seed=7,
    )
    batch = collator.collate_batch([raw, raw], force_mode="causal_ntp")
    assert batch.mode == "causal_ntp"
    assert batch.attention_allow_mask is None
    assert batch.input_ids.shape == (2, seq_len)
    assert batch.ntp_labels.shape == (2, seq_len)
    assert batch.mtp_labels.shape == (2, 3, seq_len)

    # Every inserted <reg_0..3> token must never appear as an NTP or MTP target.
    for r_id in reg_ids:
        assert not np.any(batch.ntp_labels == r_id)
        assert not np.any(batch.mtp_labels == r_id)

    # <reg_3> must predict the next real token (unmasked NTP label).
    reg3_positions = np.where(batch.input_ids[0] == reg_ids[-1])[0]
    assert len(reg3_positions) >= 2
    for pos in reg3_positions:
        assert batch.ntp_labels[0, pos] != IGNORE_INDEX


def test_prefix_lm_collator_zero_leakage_mask_and_suffix_only_losses() -> None:
    seq_len = 64
    reg_ids = (3, 4, 5, 6)
    raw = np.arange(200, 200 + seq_len + 1, dtype=np.int64)
    collator = DevelopmentalCollator(seq_len=seq_len, reg_ids=reg_ids, mtp_k=4, seed=11)

    batch = collator.collate_batch([raw], force_mode="prefix_lm")
    assert batch.mode == "prefix_lm"
    assert batch.prefix_len is not None
    p = batch.prefix_len
    mask = batch.attention_allow_mask
    assert mask is not None and mask.shape == (seq_len, seq_len)

    # 0..P-1 is fully bidirectional; P..T-1 is strictly causal; prefix never sees >= P.
    assert np.all(mask[:p, :p])
    assert not np.any(mask[:p, p:])
    for row in range(p, seq_len):
        assert np.all(mask[row, : row + 1])
        assert not np.any(mask[row, row + 1 :])

    # <reg_0..3> sit exactly at P..P+3.
    assert tuple(batch.input_ids[0, p : p + 4].tolist()) == reg_ids

    # Zero NTP or MTP loss on bidirectional prefix or <reg_0..2>.
    first_pred_pos = p + 3
    assert np.all(batch.ntp_labels[0, :first_pred_pos] == IGNORE_INDEX)
    assert np.all(batch.mtp_labels[0, :, :first_pred_pos] == IGNORE_INDEX)
    # <reg_3> predicts the first causal suffix token.
    assert batch.ntp_labels[0, first_pred_pos] == raw[p]
    # Suffix MTP horizons predict strictly future suffix tokens (never prefix tokens).
    assert batch.mtp_labels[0, 0, first_pred_pos] == raw[p + 1]
    assert batch.mtp_labels[0, 1, first_pred_pos] == raw[p + 2]
    assert batch.mtp_labels[0, 2, first_pred_pos] == raw[p + 3]


def test_build_prefix_lm_allow_mask_validation() -> None:
    with pytest.raises(ValueError):
        build_prefix_lm_allow_mask(16, 0)
    with pytest.raises(ValueError):
        build_prefix_lm_allow_mask(16, 16)


def test_prepare_corpus_shards_end_to_end_filters_and_replays(tmp_path: Path) -> None:
    external = [
        "The cat sat by the warm fire. A fox is smaller than a bear.",
        "Little birds sang in the green meadow every morning.",
        "Children read storybooks and shared apples at lunch.",
    ] * 40
    word_corpus = [
        "bear is bigger than wolf .",
        "the spoken letter name aitch matches uppercase H and lowercase h .",
        "the spoken letter name double-u matches uppercase W and lowercase w .",
    ]
    manifest_path = prepare_corpus_shards(
        external_docs=external,
        word_corpus=word_corpus,
        out_dir=tmp_path,
        target_tokens=3_000,
        vocab_size=512,
        replay_ratio=0.05,
        val_ratio=0.10,
        seed=42,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["vocab_size"] == 512
    assert manifest["train_tokens"] > 0
    assert manifest["val_tokens"] > 0
    assert manifest["leakage_filter"]["dropped_combinatorial"] > 0
    assert (tmp_path / "tokenizer.json").exists()


def test_procedural_relational_worlds_zero_leakage_and_no_benchmark_templates() -> None:
    import re

    gen = ProceduralRelationalWorldGenerator()
    filt = ZeroLeakageParaphraseFilter()
    banned = collect_entailment_lab_banned_words()
    docs = [gen.generate_doc() for _ in range(150)]
    seen_symbol_indirection = False
    seen_multispace_delim = False
    for doc in docs:
        assert filt.is_safe_document(doc)
        assert "TASK:" not in doc and "ARRAY:" not in doc and "SAMPLE:" not in doc and "FRAME:" not in doc
        assert "(\n- " not in doc, "Bullet lists must not be wrapped inside parentheses"
        if "stands for uppercase" in doc:
            seen_symbol_indirection = True
        if any(sep in doc for sep in ("   |  ", "   --  ", "   ·   ")):
            seen_multispace_delim = True

        # Verify every single-world opposition Q&A has a strictly unique valid opposite in its options.
        for block in doc.split("\n\n"):
            if "Which word is the opposite of " not in block:
                continue
            q_m = re.search(r"Which word is the opposite of ([A-Za-z]+)\?", block)
            a_m = re.search(r"(?:Answer|ANSWER|REPLY): ([A-Za-z]+)", block)
            c_m = re.search(
                r"(?:Choices|Options|OPTIONS|CANDIDATES|CHOICES):(.*?)Which word is the opposite", block, re.S
            )
            if not (q_m and a_m and c_m):
                continue
            target_q, ans = q_m.group(1), a_m.group(1)
            choices_txt = c_m.group(1)
            # Reconstruct exact 2-coloring polarity graph from premises inside this doc segment.
            prem_edges = re.findall(r"([A-Za-z]+) is the opposite of ([A-Za-z]+)\.", doc)
            opps_of_q: set[str] = set()
            for u, v in prem_edges:
                if u == target_q:
                    opps_of_q.add(v)
                if v == target_q:
                    opps_of_q.add(u)
            other_direct_opps = [w for w in opps_of_q if w != ans and re.search(rf"\b{re.escape(w)}\b", choices_txt)]
            assert not other_direct_opps, f"Ambiguous opposition options in:\n{block}"

    assert any("\n" in doc for doc in docs), "Procedural worlds should include newline-structured narratives"
    assert any(hdr in doc for doc in docs for hdr in ("Answer:", "ANSWER:", "REPLY:"))
    assert seen_symbol_indirection, "Expected case-sensitive symbol-indirection episodes"
    assert seen_multispace_delim, "Expected messy multi-space delimiters for pinned token coverage"
    assert not (set(gen.entities) & banned)
    assert not (set(gen.adjectives) & banned)
    assert not (set(gen.code_labels) & banned)


def test_collator_colon_reg_and_safe_prefix_shuffle_and_ref_nll_guards(tmp_path: Path) -> None:
    import random

    # 1. Colon boundary inserts <reg_0..3> cleanly after ':' in Causal NTP.
    colon_id = 77
    raw = np.arange(100, 165, dtype=np.int64)
    raw[[15, 35]] = colon_id
    col = DevelopmentalCollator(
        seq_len=64,
        reg_ids=(3, 4, 5, 6),
        boundary_token_ids=(),
        colon_token_id=colon_id,
        min_reg_insertions=2,
        max_reg_insertions=2,
        seed=5,
    )
    batch = col.collate_batch([raw], force_mode="causal_ntp")
    colon_pos = np.where(batch.input_ids[0] == colon_id)[0]
    assert len(colon_pos) == 2
    assert tuple(batch.input_ids[0, colon_pos[0] + 1 : colon_pos[0] + 5].tolist()) == (3, 4, 5, 6)

    # 2. _shuffle_prefix_sentences refuses to cross <eos> or split numbered list markers "1.".
    eos_id, nl_id, dot_id, d1_id = 1, 20, 21, 22
    toks_with_eos = np.array([30, 31, 32, 33, dot_id, eos_id, 40, 41, 42, 43, dot_id, 50], dtype=np.int64)
    orig = np.arange(len(toks_with_eos), dtype=np.int64)
    out_eos, _ = _shuffle_prefix_sentences(
        toks_with_eos,
        orig,
        sentence_end_ids=frozenset({dot_id, nl_id}),
        rng=random.Random(1),
        eos_id=eos_id,
        newline_id=nl_id,
    )
    assert np.array_equal(out_eos, toks_with_eos)

    toks_list = np.array([d1_id, dot_id, 30, nl_id, d1_id, dot_id, 31, nl_id, 32, 33, 34, 35], dtype=np.int64)
    out_list, _ = _shuffle_prefix_sentences(
        toks_list,
        np.arange(len(toks_list), dtype=np.int64),
        sentence_end_ids=frozenset({dot_id, nl_id}),
        rng=random.Random(1),
        eos_id=eos_id,
        newline_id=nl_id,
        digit_ids=frozenset({d1_id}),
    )
    assert np.array_equal(out_list, toks_list)

    # 3. resolve_ref_nll_paths rejects mismatched vocab_size and mismatched token length.
    writer = ShardWriter(tmp_path / "shards", split="train", max_tokens_per_shard=1000)
    writer.add_tokens([10, 11, 12, 13, 14, 15])
    shards = writer.finalize()
    ref_dir = tmp_path / "ref_nll"
    ref_dir.mkdir()
    np.zeros((6,), dtype=np.uint8).tofile(ref_dir / "train_0000.ref_nll.u8")
    (ref_dir / "ref_nll_meta.json").write_text(json.dumps({"vocab_size": 4096}), encoding="utf-8")
    assert resolve_ref_nll_paths(shards, ref_dir, expected_vocab_size=4096) == [ref_dir / "train_0000.ref_nll.u8"]
    with pytest.raises(ValueError, match="vocab_size"):
        resolve_ref_nll_paths(shards, ref_dir, expected_vocab_size=8192)
    np.zeros((4,), dtype=np.uint8).tofile(ref_dir / "train_0000.ref_nll.u8")
    with pytest.raises(ValueError, match="token count mismatch"):
        resolve_ref_nll_paths(shards, ref_dir, expected_vocab_size=4096)


def test_clean_developmental_text_fixes_mojibake_and_wiki_markup() -> None:
    raw = (
        "Itâ€™s a story about rivers and mountains in northern Europe.\n"
        "|- bgcolor=#fff\n"
        "| col1 || col2\n"
        "Clean factual sentence here describing geography and climate in simple English."
    )
    cleaned = clean_developmental_text(raw, strip_wiki_markup=True)
    assert "It's a story" in cleaned
    assert "bgcolor" not in cleaned
    assert "||" not in cleaned
    assert "Clean factual sentence here" in cleaned


def test_prefix_fim_collator_disjoint_span_infilling_and_rho_alignment() -> None:
    seq_len = 64
    reg_ids = (3, 4, 5, 6)
    raw = np.arange(300, 300 + seq_len + 1, dtype=np.int64)
    raw_ref = np.linspace(0.5, 4.0, seq_len + 1, dtype=np.float32)
    vocab_floor = np.ones((512,), dtype=np.float32)
    vocab_floor[310] = 1.4

    collator = DevelopmentalCollator(
        seq_len=seq_len,
        reg_ids=reg_ids,
        mtp_k=4,
        fim_prob=0.2,
        min_fim_span=4,
        max_fim_span=10,
        seed=19,
    )
    batch = collator.collate_batch(
        [raw],
        force_mode="prefix_fim",
        raw_ref_nll=[raw_ref],
        vocab_weight_floor=vocab_floor,
    )
    assert batch.mode == "prefix_fim"
    assert batch.prefix_len is not None
    p = batch.prefix_len
    assert tuple(batch.input_ids[0, p : p + 4].tolist()) == reg_ids
    assert DEFAULT_FIM_SENTINEL_ID in batch.input_ids[0, :p].tolist()

    # Prefix real tokens and supervised suffix real tokens must be 100% disjoint (zero copy shortcut).
    prefix_real = {int(t) for t in batch.input_ids[0, :p] if t >= 300}
    suffix_real = {int(t) for t in batch.ntp_labels[0, p + 3 :] if t >= 300}
    assert prefix_real.isdisjoint(suffix_real)

    # Zero supervision on prefix or <reg_0..2>.
    assert np.all(batch.ntp_labels[0, : p + 3] == IGNORE_INDEX)
    assert batch.ntp_ref_nll is not None and batch.mtp_ref_nll is not None
    assert batch.ntp_weight_floor is not None and batch.mtp_weight_floor is not None
    assert np.all(batch.ntp_ref_nll[0, : p + 3] == 0.0)


def test_self_rho_quantize_roundtrip_and_freq_floor_table(tmp_path: Path) -> None:
    vals = np.array([0.0, 0.25, 3.14, 15.0], dtype=np.float32)
    rt = dequantize_nll_uint8(quantize_nll_uint8(vals))
    assert np.allclose(rt[:3], [0.0, 0.25, 3.15], atol=0.03)
    assert rt[3] == pytest.approx(12.75, abs=1e-4)

    writer = ShardWriter(tmp_path, split="train", max_tokens_per_shard=1000)
    writer.add_tokens([20] * 400 + [21] * 50 + [22] * 5)
    shards = writer.finalize()
    floor = build_token_freq_floor_table(shards, vocab_size=64)
    assert floor.shape == (64,)
    assert floor[22] > floor[20]
    assert np.all(floor[:16] >= 1.0)


def test_prepare_wsd_curriculum_shards_shared_tokenizer_and_store_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dev_slm.data.prepare_corpus as prep_mod
    from dev_slm.memory import TokenIdEpisodicStore
    from dev_slm.memory.store import main as store_main
    from dev_slm.tokenizer import DevelopmentalTokenizer

    base_docs = [
        "Once upon a time a gentle fox walked across the bright meadow and met a small owl.",
        "The wooden bridge crossed a clear river where green frogs sang every quiet evening.",
        "Solar energy warms lakes and oceans, creating soft clouds that drift across tall hills.",
        "Each autumn the village bakers shared warm bread and sweet apples beside the stone well.",
    ] * 40

    def _stream_factory(_stage_name: str, _stage_seed: int, preset: dict[str, float]):
        return [("local_story", iter(base_docs), max(0.1, 1.0 - preset["procedural_ratio"]))]

    curr_dir = tmp_path / "wsd_shards"
    curr_path = prepare_wsd_curriculum_shards(
        stream_factory=_stream_factory,
        out_dir=curr_dir,
        target_tokens=15_000,
        vocab_size=512,
        val_ratio=0.10,
        seed=17,
    )
    assert curr_path.exists()
    curr = json.loads(curr_path.read_text(encoding="utf-8"))
    assert curr["schema_version"] == "dev-slm-wsd-curriculum-v1"
    assert curr["vocab_size"] == 512
    assert set(curr["stages"].keys()) == {"phase_a", "phase_b", "phase_c"}

    root_tok = DevelopmentalTokenizer.load(curr_dir / curr["tokenizer"])
    assert root_tok.vocab_size == 512

    for phase_name, rel_dir in curr["stages"].items():
        stage_dir = curr_dir / rel_dir
        m = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
        assert m["vocab_size"] == 512
        assert m["train_tokens"] > 0
        assert m["val_tokens"] > 0
        stage_tok = DevelopmentalTokenizer.load(stage_dir / m["extra"]["tokenizer"])
        assert stage_tok.vocab_size == root_tok.vocab_size
        assert [stage_tok.id_to_token(i) for i in range(64)] == [root_tok.id_to_token(i) for i in range(64)]
        assert curr["stage_tokens"][phase_name]["train_tokens"] == m["train_tokens"]

    # Verify episodic store CLI auto-discovers shards across curriculum_manifest.json stages.
    monkeypatch.setattr(
        prep_mod,
        "load_entailment_lab_word_corpus_grouped",
        lambda seed=42: (["A quiet river flows gently toward the wide valley."], []),
    )
    store_dir = tmp_path / "wsd_store"
    store_main(
        [
            "--shard-dir",
            str(curr_dir),
            "--out-dir",
            str(store_dir),
            "--max-episodes",
            "24",
            "--max-shard-windows",
            "32",
        ]
    )
    store = TokenIdEpisodicStore.load(store_dir)
    assert len(store) > 1


def test_plain_english_qa_generator_zero_leakage_disjoint_and_shards(tmp_path: Path) -> None:
    import re

    from dev_slm.tokenizer import DevelopmentalTokenizer

    gen = PlainEnglishQAGenerator(PlainEnglishQAConfig(seed=77))
    filt = ZeroLeakageParaphraseFilter()
    banned = collect_entailment_lab_banned_words()

    for pool in (gen.names, gen.objects, gen.containers, gen.places, gen.towns, gen.animals, gen.materials, gen.colors):
        assert not ({w.lower() for w in pool} & banned)

    docs = [gen.generate_doc() for _ in range(120)]
    joined = "\n".join(docs)
    for doc in docs:
        assert filt.is_safe_document(doc)
        assert "Question:" in doc and "Answer:" in doc
        assert "TASK:" not in doc and "ARRAY:" not in doc and "SAMPLE:" not in doc
    assert "Passage:" in joined
    assert "opposite of" in joined
    assert "How many" in joined
    assert any(q in joined for q in ("taller than", "faster than", "miles", "coins", "pounds", "minutes"))

    # Verify prepare_corpus_shards works with plain_qa_ratio cleanly.
    tok = DevelopmentalTokenizer.train(docs, vocab_size=512, min_frequency=2)
    m_path = prepare_corpus_shards(
        weighted_streams=[("prose", iter(["Clara walked beside the meadow at dusk."] * 40), 0.5)],
        plain_qa_ratio=0.5,
        out_dir=tmp_path / "qa_shards",
        target_tokens=4_000,
        vocab_size=tok.vocab_size,
        val_ratio=0.1,
        seed=9,
        tokenizer=tok,
    )
    m = json.loads(m_path.read_text(encoding="utf-8"))
    assert m["extra"]["plain_qa_ratio"] == 0.5
    assert m["extra"]["source_tokens"]["plain_english_qa"] > 0
    assert re.search(r"^[0-9]+$", str(m["train_tokens"]))
