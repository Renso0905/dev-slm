"""Phase 5 checks on isolated synthetic records only."""

from dataclasses import replace

import numpy as np
import pytest

from dev_slm.data.corpus import PackedCorpus, validate_pack, verify_files
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.workshop import render
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import POOL, SOURCES


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(["The lamp stood near a kite. A wagon carried our drum."] * 10, vocab_size=768)


@pytest.mark.parametrize("mode", ["prefix_lm", "causal_ntp"])
def test_segment_fence(mode, tok):
    row = Observation(
        Book(Scope("paper", "train"), ()), (33,) * 135, "dialogue", mode, False, segments=((34, 35, 36), (38, 39))
    )
    batch = collate([row], tok)
    (tail,) = batch.segments
    assert tail.mode == "causal_ntp" and tail.prefix_len is None
    assert tail.ntp_labels.tolist() == [[35, 36, tok.eos_id], [39, tok.eos_id, -100]]
    assert tail.mtp_labels[0, 0].tolist() == [36, tok.eos_id, -100]
    assert tail.mtp_labels[1, 0].tolist() == [tok.eos_id, -100, -100]
    assert batch.batch.ntp_labels[0, 138] == tok.eos_id
    assert np.all(batch.batch.ntp_labels[0, 139:] == -100)
    assert batch.stats["physical"] == 1024 and batch.stats["valid"] == 144
    assert batch.stats["scored"][0] == int((batch.batch.ntp_labels != -100).sum()) + 5
    other = collate([replace(row, segments=((41, 42), (38, 39)))], tok)
    np.testing.assert_array_equal(batch.batch.input_ids, other.batch.input_ids)
    np.testing.assert_array_equal(batch.batch.ntp_labels, other.batch.ntp_labels)


def test_reject_mixed_sources_and_invalid_release(tok, tmp_path):
    row = Observation(Book(Scope("paper", "train"), ()), (33,) * 135, "replay", "causal_ntp", False)
    for tail in [((2,),), ((35,) * 900,), ((),)]:
        with pytest.raises(ValueError):
            collate([replace(row, segments=tail)], tok)
    book = Book(row.book.scope, (Record("facts", "a", "semantic", "The shape is round.", "guide"),))
    with pytest.raises(ValueError):
        collate([replace(row, book=book, segments=((35, 36),))], tok)
    for lengths in [[], [128, 45], [129, 0], [1019, 2]]:
        with pytest.raises(ValueError):
            validate_pack(lengths)
    with pytest.raises(ValueError):
        verify_files(tmp_path, dict(schema="wrong"))
    # Bypassing __init__ must still model both schema states introduced by 5J.
    for review_only in (False, True):
        candidate = PackedCorpus.__new__(PackedCorpus)
        candidate.review_only = review_only
        candidate.approval = None
        with pytest.raises(PermissionError, match="Independent release review required"):
            candidate.identity()


def test_workshop_determinism_and_split(tok):
    for skill in range(13):
        src = next(src for src, pool in zip(SOURCES, POOL) if skill in pool)
        w = dict(id=skill + 1, source=src, cursor=skill, skill=skill, retrieval=0, difficulty=1, memory=True)
        s, ids, b = render(w, tok)
        assert render(w, tok) == (s, ids, b)
        assert list(ids) == tok.encode(s) and 850 <= len(ids) <= 1020
        reserve, _, r = render(w, tok, validation=True)
        assert s != reserve and r.scope != b.scope
        assert all(x.collection in ("semantic", "episodic", "procedural") for x in b.records)
