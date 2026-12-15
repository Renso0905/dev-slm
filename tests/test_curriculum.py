"""Developmental order, isolation, and controls for M8."""

from __future__ import annotations

import random

import numpy as np
import pytest

from dev_slm.data.curriculum import STAGES, Curriculum, schedule
from dev_slm.eval.continuation import check_curriculum
from dev_slm.eval.curriculum_probe import cases
from dev_slm.memory import HELD_OUT_CHAIN_NODE_WORDS
from dev_slm.tokenizer import DevelopmentalTokenizer


def make(mode="ordered"):
    return Curriculum([4, 5, 6, 7] * 8, 1701, mode, banned=HELD_OUT_CHAIN_NODE_WORDS | {"otter", "kora"})


def test_schedule_preserves_depth_and_ordinary_slots():
    depths = [4, 5, 6, 7, 8] * 32
    a = schedule(depths, 1701, "ordered")
    b = schedule(depths, 1701, "shuffled")
    assert a != b and a.keys() == b.keys()
    assert all(i % 4 >= 2 for i in a)
    assert sorted((uid, depths[i]) for i, uid in a.items()) == sorted((uid, depths[i]) for i, uid in b.items())
    with pytest.raises(ValueError):
        schedule([5] * 31, 0, "ordered")


def test_progression_and_no_official_prompts_or_heldout_entities():
    c = make()
    rng = random.Random(31)
    for stage in range(1, 9):
        for _ in range(32):
            x = c.scene(stage, rng)
            assert not set(x.names).intersection(HELD_OUT_CHAIN_NODE_WORDS | {"otter", "kora"})
            assert len(x.names) == len(set(x.names))
            text = "\n".join((*x.observations, x.account))
            assert c.filter.is_safe_document(text)
            assert not any(marker in text.upper() for marker in ("TASK:", "SAMPLE:", "ARRAY:", "ANSWER:", "?"))
            if stage in (2, 3, 4, 5):
                assert len(x.observations) == max(1, stage - 2)
            if stage == 3:
                a, b = x.names
                assert x.account.index(" " + b + " ") < x.account.index(" " + a + ".")
            if stage == 7:
                assert set(x.names) <= set(c.codes)


def test_identical_content_hash_but_different_order_and_private_spans():
    tok = DevelopmentalTokenizer.train(["Inspection of tags on the display."] * 16, vocab_size=512, min_frequency=2)
    audits = {}
    for mode in ("ordered", "shuffled"):
        c = make(mode)
        for step, uid in c.plan.items():
            windows = np.full((2, 128), -1, dtype=np.int64)
            memory = c.batch(step, windows, tok, prefix=32, target=96, budget=256)
            assert (windows >= 0).all()
            if uid >= 14:
                assert memory is not None
                assert memory.chunk_tok_valid.any(-1).all()
                assert not memory.chunk_tok_valid.sum(-1).gt(256).any()
                assert memory.target_pos_ep_idx is None
            else:
                assert memory is None
        audit = c.audit()
        assert all(audit["rows"][stage] == 4 for stage in STAGES)
        assert audit["rows"]["memory_rows"] == 4
        audits[mode] = {"training": {"curriculum": audit}}
    check_curriculum(audits)
    audits["ordered"]["training"]["curriculum"]["exposure_sha256"] = "different"
    with pytest.raises(ValueError, match="exposure"):
        check_curriculum(audits)


def test_filter_fails_closed(monkeypatch):
    c = make()
    monkeypatch.setattr(c.filter, "is_safe_document", lambda _: False)
    with pytest.raises(ValueError, match="safe scene"):
        c.scene(4, random.Random(1))


def test_transfer_cases_have_ambiguous_lexical_support_and_balanced_targets():
    for kind, anchor, direction, options, variants in cases(list("abcdefghijkl"), sets=4):
        assert sum(target for _, target in variants) == len(variants) // 2
        for facts, target in variants:
            assert all(
                sum(word in s.split(" comes before ") for s in (f.rstrip(".") for f in facts)) == 1 for word in options
            )
            edges = [s.rstrip(".").split(" comes before ") for s in facts]
            follow = dict(edges) if direction == "after" else {b: a for a, b in edges}
            dest = follow[anchor]
            if kind == "two_link":
                dest = follow[dest]
            assert dest == options[target]
