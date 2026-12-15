"""Mandatory tokenizer invariants from SLM_BLUEPRINT.md v1.2 Section 2."""

from __future__ import annotations

import string
from pathlib import Path

import pytest

from dev_slm.tokenizer import (
    CAPS_TOKEN,
    CONTROL_TOKENS,
    PINNED_EXTRA_DELIMITERS,
    PINNED_ONSET_LETTERS,
    PINNED_ONSET_SYMBOLS,
    PROTECTED_RELATIONAL_SYMBOLS,
    DevelopmentalTokenizer,
    detokenize_pieces,
    pretokenize_pieces,
)

_SAMPLE_CORPUS = [
    "The cat sat on the mat and watched a wolf near the park.",
    "The bear is bigger than wolf . The wolf is bigger than fox .",
    "A firefighter carried water to the forest fire.",
    "Find the uppercase letter double-u and the lowercase letter aitch.",
    "She can't see John's pull-out bed in the cabin.",
    "On the open page you spot apple, banana, and bread.",
] * 30


@pytest.fixture(scope="module")
def trained_tokenizer() -> DevelopmentalTokenizer:
    return DevelopmentalTokenizer.train(_SAMPLE_CORPUS, vocab_size=512, min_frequency=2)


def test_pretokenizer_absorbs_single_space_without_prose_bloat() -> None:
    pieces = pretokenize_pieces("The cat sat on the mat.")
    assert pieces == ["▁The", "▁cat", "▁sat", "▁on", "▁the", "▁mat", "."]
    assert detokenize_pieces(pieces) == "The cat sat on the mat."


def test_pretokenizer_internal_contractions_and_double_u() -> None:
    assert pretokenize_pieces("Find the uppercase letter double-u.") == [
        "▁Find",
        "▁the",
        "▁uppercase",
        "▁letter",
        "▁double",
        "-",
        "u",
        ".",
    ]
    assert pretokenize_pieces("She can't see John's pull-out bed.") == [
        "▁She",
        "▁can",
        "'",
        "t",
        "▁see",
        "▁John",
        "'",
        "s",
        "▁pull",
        "-",
        "out",
        "▁bed",
        ".",
    ]
    # Quoted word still gets onset marker because previous token is not alpha.
    assert pretokenize_pieces("'wolf'") == ["'", "▁wolf", "'"]


def test_control_slots_and_exact_vocab_size(trained_tokenizer: DevelopmentalTokenizer) -> None:
    assert trained_tokenizer.vocab_size == 512
    assert trained_tokenizer.bos_id == 0
    assert trained_tokenizer.eos_id == 1
    assert trained_tokenizer.pad_id == 2
    assert trained_tokenizer.reg_ids == (3, 4, 5, 6)
    for idx, tok in enumerate(CONTROL_TOKENS):
        assert trained_tokenizer.token_to_id(tok) == idx


@pytest.mark.parametrize("word", ["wolf", "firefighter", "timberland", "Wolf"])
def test_word_onset_invariance_across_bof_space_newline_messy(
    trained_tokenizer: DevelopmentalTokenizer, word: str
) -> None:
    base_ids = tuple(trained_tokenizer.encode(word))
    assert len(base_ids) >= 1
    assert tuple(trained_tokenizer.encode(f" {word}")) == base_ids
    assert tuple(trained_tokenizer.encode(f"\n{word}"))[-len(base_ids) :] == base_ids
    assert tuple(trained_tokenizer.encode(f"   {word}"))[-len(base_ids) :] == base_ids
    assert tuple(trained_tokenizer.encode(f"ARRAY:\n{word}"))[-len(base_ids) :] == base_ids
    assert tuple(trained_tokenizer.encode(f"   |  {word}"))[-len(base_ids) :] == base_ids
    assert tuple(trained_tokenizer.encode(f"  // {word}"))[-len(base_ids) :] == base_ids
    assert tuple(trained_tokenizer.encode(f"   --  {word}"))[-len(base_ids) :] == base_ids
    assert trained_tokenizer.encode_word(f"   {word}") == base_ids


def test_all_10_relational_symbols_and_52_letters_are_single_invariant_ids(
    trained_tokenizer: DevelopmentalTokenizer,
) -> None:
    for sym, pinned in zip(PROTECTED_RELATIONAL_SYMBOLS, PINNED_ONSET_SYMBOLS, strict=True):
        expected_id = trained_tokenizer.token_to_id(pinned)
        assert expected_id is not None, f"Missing pinned symbol {pinned}"
        for ctx in (sym, f" {sym}", f"\n{sym}", f"   {sym}", f"   |  {sym}", f"ANSWER: {sym}"):
            ids = trained_tokenizer.encode(ctx)
            assert ids[-1] == expected_id, f"Symbol {sym!r} drifted in context {ctx!r}: {ids}"

    for ch, pinned in zip(string.ascii_uppercase + string.ascii_lowercase, PINNED_ONSET_LETTERS, strict=True):
        expected_id = trained_tokenizer.token_to_id(pinned)
        assert expected_id is not None, f"Missing pinned letter {pinned}"
        for ctx in (ch, f" {ch}", f"\n{ch}", f"1. {ch}"):
            assert trained_tokenizer.encode(ctx)[-1] == expected_id

    # Strict case preservation (Reading L3A vs L3B)
    for upper, lower in zip(string.ascii_uppercase, string.ascii_lowercase, strict=True):
        assert trained_tokenizer.encode(upper) != trained_tokenizer.encode(lower)


def test_double_u_does_not_fire_standalone_u(trained_tokenizer: DevelopmentalTokenizer) -> None:
    standalone_u_id = trained_tokenizer.token_to_id("▁u")
    assert standalone_u_id is not None
    ids = trained_tokenizer.encode("Find the lowercase letter double-u.")
    assert standalone_u_id not in ids


def test_prompt_is_exact_token_prefix_of_choice_and_boundary(trained_tokenizer: DevelopmentalTokenizer) -> None:
    prompt = "TASK: MUTUAL ENTAILMENT\nFRAME: COORDINATION\nRELATION: =\nSAMPLE: wolf\nARRAY:\n1. >>\n2. fox\nANSWER:"
    prompt_ids = trained_tokenizer.encode(prompt)
    for choice in (">>", "fox", "firefighter", "W"):
        full_ids = trained_tokenizer.encode(f"{prompt} {choice}\n")
        assert full_ids[: len(prompt_ids)] == prompt_ids
        assert len(full_ids) > len(prompt_ids)


def test_byte_fallback_and_save_load_roundtrip(trained_tokenizer: DevelopmentalTokenizer, tmp_path: Path) -> None:
    text = "café 🚀 wolf"
    ids = trained_tokenizer.encode(text)
    assert len(ids) > 0
    assert trained_tokenizer.decode(ids) == text

    saved = trained_tokenizer.save(tmp_path / "tok.json")
    reloaded = DevelopmentalTokenizer.load(saved)
    assert reloaded.vocab_size == trained_tokenizer.vocab_size
    assert reloaded.encode(text) == ids
    assert reloaded.decode(ids) == text


def test_caps_shift_factorizes_all_caps_words_and_roundtrips_losslessly(
    trained_tokenizer: DevelopmentalTokenizer,
) -> None:
    assert trained_tokenizer.uses_caps_shift is True
    caps_id = trained_tokenizer.token_to_id(CAPS_TOKEN)
    assert caps_id == 11

    # Single uppercase letters stay atomic (Reading L3A/3B unaffected), multi-letter ALL-CAPS shift via <caps>.
    assert pretokenize_pieces("W") == ["▁W"]
    assert pretokenize_pieces("TASK: MUTUAL ENTAILMENT\nNON-IDENTICAL") == [
        CAPS_TOKEN,
        "▁task",
        ":",
        CAPS_TOKEN,
        "▁mutual",
        CAPS_TOKEN,
        "▁entailment",
        "\n",
        CAPS_TOKEN,
        "▁non",
        "-",
        CAPS_TOKEN,
        "identical",
    ]

    sample = "TASK: MUTUAL ENTAILMENT\nFRAME: COORDINATION\nNON-IDENTICAL\nSAMPLE: wolf\nANSWER: W\n"
    ids = trained_tokenizer.encode(sample)
    assert caps_id in ids
    # ALL-CAPS word shares its exact lowercase subword tokens immediately after <caps>.
    wolf_lower_ids = trained_tokenizer.encode("wolf")
    wolf_upper_ids = trained_tokenizer.encode("WOLF")
    assert wolf_upper_ids == [caps_id, *wolf_lower_ids]
    assert trained_tokenizer.encode_word("   WOLF") == tuple(wolf_upper_ids)
    # Lossless roundtrip even when decoded with skip_special_tokens=True.
    assert trained_tokenizer.decode(ids, skip_special_tokens=True) == sample

    # <caps> must not bleed across a skipped <eos>, and BPE must not learn phantom "<c" / "aps>" merges.
    bleed_ids = [caps_id, trained_tokenizer.eos_id, *wolf_lower_ids]
    assert trained_tokenizer.decode(bleed_ids, skip_special_tokens=True) == "wolf"
    assert trained_tokenizer.token_to_id("<c") is None
    assert trained_tokenizer.token_to_id("aps>") is None


def test_pinned_extra_delimiters_are_single_tokens(trained_tokenizer: DevelopmentalTokenizer) -> None:
    for delim in PINNED_EXTRA_DELIMITERS:
        tid = trained_tokenizer.token_to_id(delim)
        assert tid is not None, f"Missing pinned delimiter {delim!r}"
        assert trained_tokenizer.encode(delim) == [tid]


def test_encode_word_preserves_compounds_and_all_caps_hyphens(trained_tokenizer: DevelopmentalTokenizer) -> None:
    for term in ("double-u", "pull-out", "NON-IDENTICAL", "WOLF"):
        expected = tuple(trained_tokenizer.encode(term))
        assert trained_tokenizer.encode_word(term) == expected
        assert trained_tokenizer.encode_word(f"   {term}  ") == expected
        assert trained_tokenizer.encode_word(f"\n{term}\n") == expected
