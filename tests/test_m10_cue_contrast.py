"""CPU unit tests for M10-A within-group cue-contrast curriculum and token-0 telemetry."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.data.cue_contrast import (
    CUBE_FRAMES,
    ORDERED_FRAMES,
    PREFIX,
    TARGET,
    CueContrast,
    memory_spans,
    one_link_direction_pair,
    one_link_relation_pair,
    two_link_cue_pair,
    two_link_switch_cube,
)
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES
from dev_slm.memory import HELD_OUT_CHAIN_NODE_WORDS
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import next_loss, next_loss_and_tok0, prefix_targets

NAMES = ("otter", "falcon", "badger", "meadow", "velvet", "beaver")


def _tokenizer() -> DevelopmentalTokenizer:
    corpus = [
        " ".join(_CANDIDATE_ENTITIES),
        " ".join(x for f in ORDERED_FRAMES for x in f),
        " ".join(x for f in CUBE_FRAMES for x in f),
        "We sat by the desk, opened the small notebook, checked every card in the ledger, and read the entry that "
        "The quiet clerk sorted the paper slips on the wooden table and carefully copied down the mark that "
        "After checking every single slip inside the wooden box, I looked down at the record for the item that "
        "That finishes the short note in the ledger. That completes the entry in the small book. "
        "That settles the record on the page. is near is the opposite of means the same as.",
    ] * 24
    return DevelopmentalTokenizer.train(corpus, vocab_size=2048, min_frequency=2)


def test_cue_pairs_hold_memory_fixed_and_flip_answer():
    rng = random.Random(17)
    tok = _tokenizer()
    for style in range(3):
        for fn in (
            lambda r: one_link_direction_pair(NAMES, 0, style, r),
            lambda r: one_link_relation_pair(NAMES, style, r),
            lambda r: two_link_cue_pair(NAMES, style, r),
        ):
            pair = fn(rng)
            assert len(pair) == 2
            a0, a1 = pair
            assert a0.facts == a1.facts
            assert a0.prefix != a1.prefix
            assert a0.answer == a1.foil and a1.answer == a0.foil and a0.answer != a1.answer
            for acc in pair:
                joined = " ".join((*acc.facts, acc.prefix, acc.text))
                assert not any(bad in joined for bad in ("?", "Question:", "Answer:", "TASK:", "ARRAY:", "CHOICES:"))
                b_spans = memory_spans(acc, tok.encode, "bound", 96)
                r_spans = memory_spans(acc, tok.encode, "roles", 96)
                assert [len(s) for s in b_spans] == [len(s) for s in r_spans]
                assert Counter(sum(b_spans, ())) == Counter(sum(r_spans, ()))


def test_switch_cubes_balance_all_seven_frames_and_roles_invariant():
    tok = _tokenizer()
    rng = random.Random(23)
    for f_idx in range(len(CUBE_FRAMES)):
        cube = two_link_switch_cube(NAMES, f_idx, f_idx % 3, rng)
        assert len(cube) == 4
        assert len({a.prefix for a in cube}) == 1
        assert sorted(Counter(a.answer for a in cube).values()) == [2, 2]
        roles = [memory_spans(a, tok.encode, "roles", 96) for a in cube]
        bounds = [memory_spans(a, tok.encode, "bound", 96) for a in cube]
        # Unpaired roles control sees identical memory tokens across all 4 link switches.
        assert all(sum(r, ()) == sum(roles[0], ()) for r in roles)
        assert len({tuple(b) for b in bounds}) == 4
        for i, acc in enumerate(cube):
            for bit in (1, 2):
                assert acc.answer != cube[i ^ bit].answer


def test_matched_exposure_and_token0_telemetry_parity():
    tok = _tokenizer()
    audits = {}
    sample_mb = None
    for mode in ("bound", "roles"):
        c = CueContrast([4] * 4, 1701, mode, tok, banned=HELD_OUT_CHAIN_NODE_WORDS | {"otter"})
        assert "otter" not in c.names
        assert set(c.names).isdisjoint(HELD_OUT_CHAIN_NODE_WORDS)
        for step in sorted(c.plan):
            mbs = c.micro_batches(step, tok, 384, 96, micro_rows=32)
            assert sum(w.shape[0] * TARGET for w, _, _ in mbs) == 384
            for w, mem, foils in mbs:
                assert w.shape[1] == PREFIX + TARGET
                assert foils.shape == (w.shape[0],)
                assert mem.chunk_tok_valid.any(-1).all()
                if mode == "bound" and sample_mb is None:
                    sample_mb = (w[:4], mem, foils[:4])
        audits[mode] = c.audit()

    assert audits["bound"]["exposure_sha256"] == audits["roles"]["exposure_sha256"]
    assert audits["bound"]["rows"] == audits["roles"]["rows"]
    assert audits["bound"]["packing_sha256"] != audits["roles"]["packing_sha256"]

    # Verify next_loss_and_tok0 matches next_loss exactly.
    cfg = RecursiveSlmConfig(
        tier="tiny-m10",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        lora_rank=4,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        use_episodic_memory=True,
        use_null_mem_bias=True,
    )
    torch.manual_seed(5)
    model = RecursiveSLM(cfg).eval()
    c_small = CueContrast([4] * 4, 1701, "bound", tok, banned=HELD_OUT_CHAIN_NODE_WORDS)
    w, mem, foils = c_small.micro_batches(2, tok, 96, 96, micro_rows=16)[0]
    inputs, labels, allow = prefix_targets(torch.as_tensor(w), tok.reg_ids, PREFIX)
    foils_t = torch.as_tensor(foils)
    with torch.no_grad():
        ref = next_loss(model, inputs, labels, allow, loops=2, memory=mem)
        got, tel = next_loss_and_tok0(model, inputs, labels, allow, loops=2, memory=mem, foils=foils_t)
    assert np.isclose(got.item(), ref.item(), atol=1e-5)
    assert 0.0 <= tel["tok0_acc"] <= 1.0 and tel["tok0_nll"] > 0.0 and tel["prose_nll"] > 0.0


def test_rejects_invalid_budget_or_unsafe_document(monkeypatch):
    tok = _tokenizer()
    c = CueContrast([4] * 4, 11, "bound", tok, banned=HELD_OUT_CHAIN_NODE_WORDS)
    with pytest.raises(ValueError, match="budget"):
        c.micro_batches(2, tok, 96, 2)
    monkeypatch.setattr(c.filter, "is_safe_document", lambda _: False)
    with pytest.raises(ValueError, match="Unsafe"):
        c.micro_batches(2, tok, 96, 96)


def test_diverse_cue_contrast_matched_exposure_and_purity():
    from dev_slm.data.cue_diverse import (
        _CLOSERS,
        _CLOZE_TEMPLATES,
        _DIRECT_TEMPLATES,
        _EXAMPLE_BLOCKS,
        _PAD_LEADS,
        _SHORT_TEMPLATES,
        MICRO_PREFIX_LENS,
        DiverseCueContrast,
    )

    corpus = [
        " ".join(_CANDIDATE_ENTITIES),
        " ".join(x for f in ORDERED_FRAMES for x in f),
        " ".join(x for f in CUBE_FRAMES for x in f),
        " ".join(_SHORT_TEMPLATES).format(cue="comes after", a="otter"),
        " ".join(_DIRECT_TEMPLATES).format(cue="comes after", a="otter"),
        " ".join(_CLOZE_TEMPLATES).format(inv_cue="comes before", a="otter"),
        " ".join(_PAD_LEADS),
        " ".join(_EXAMPLE_BLOCKS).format(x="otter", y="badger", cue="comes after"),
        " ".join(_CLOSERS).format(ans="otter"),
        "is near is the opposite of means the same as.",
    ] * 24
    tok = DevelopmentalTokenizer.train(corpus, vocab_size=2048, min_frequency=2)

    audits = {}
    seen_prefix_lens = set()
    for mode in ("bound", "roles"):
        c = DiverseCueContrast([4] * 4, 1701, mode, tok, banned=HELD_OUT_CHAIN_NODE_WORDS | {"otter"})
        assert "otter" not in c.names
        for step in sorted(c.plan):
            mbs = c.micro_batches(step, tok, 768, 96, micro_rows=32)
            assert sum(w.shape[0] * TARGET for w, _, _, _ in mbs) == 768
            for w, mem, foils, p_len in mbs:
                seen_prefix_lens.add(p_len)
                assert w.shape[1] == p_len + TARGET
                assert foils.shape == (w.shape[0],)
                assert mem.chunk_tok_valid.any(-1).all()
                decoded = tok.decode(w[0].tolist())
                assert not any(bad in decoded for bad in ("?", "Question:", "Answer:", "TASK:", "ARRAY:", "CHOICES:"))
        audits[mode] = c.audit()

    assert seen_prefix_lens == set(MICRO_PREFIX_LENS)
    assert audits["bound"]["exposure_sha256"] == audits["roles"]["exposure_sha256"]
    assert audits["bound"]["rows"] == audits["roles"]["rows"]
    assert audits["bound"]["packing_sha256"] != audits["roles"]["packing_sha256"]

