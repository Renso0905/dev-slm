"""Tense-balanced routing, matched interventions and frozen v4.1.9 exports."""

import hashlib
from itertools import product

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid import bundle_v418, bundle_v419
from dev_slm_liquid.binding import V418
from dev_slm_liquid.language_v418 import PREFIX, WIDTH
from dev_slm_liquid.model import scratch
from dev_slm_liquid.relations_v419 import PredicateReader, fit, inflections
from dev_slm_liquid.score_v419 import COUNT, QUERIES, RECORDS, forms, panel
from dev_slm_liquid.study_v412 import validate_facts


class ToyTokenizer:
    vocab_size = 8192
    names = ("call", "calls", "called", "jump", "jumps", "jumped", "keep", "keeps", "kept")

    def decode(self, ids):
        return self.names[ids[0] - 20]

    def id_to_token(self, i):
        return "s" if i == 31 else "_"


def language():
    keys = torch.tensor([[0, 0, 0, i] for i in range(20, 29)])
    vectors = torch.eye(9, WIDTH)
    fingerprint = hashlib.sha256(keys.numpy().tobytes() + vectors.numpy().tobytes()).hexdigest()
    return dict(keys=keys, vectors=vectors, stats=dict(prefix=PREFIX, mode="stories", fingerprint=fingerprint))


def test_families_use_only_attested_lexical_evidence():
    table = PredicateReader(**fit(ToyTokenizer(), language()))
    vectors = table.lookup(torch.arange(20, 29))
    torch.testing.assert_close(vectors[::3], vectors[1::3])
    torch.testing.assert_close(vectors[::3], vectors[2::3])
    torch.testing.assert_close(vectors[::3] @ vectors[::3].T, torch.eye(3))
    assert not table.lookup(torch.tensor([42])).any()
    assert inflections("carry", set()) == ("carry", "carries", "carried")
    assert inflections("wait", {"waited"}) == ("wait", "waits", "waited")
    assert inflections("stop", {"stopped"}) == ("stop", "stops", "stopped")


def inputs(device):
    # Two records for one source and a competing record from a different subject.
    src = torch.tensor([[40, 20, 31, 50, 40, 21, 51, 41, 22, 52]], device=device)
    source = (src == 40) | (src == 41)
    facts = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 3, 3, 3]], device=device)
    within = facts[:, :, None] == facts[:, None]
    return src, source, within


def reader(device="cpu"):
    keys = torch.tensor([20, 21, 22, 23, 20 * 8192 + 31, 30 * 8192 + 31])
    centers = torch.eye(3, WIDTH)
    continuation = torch.zeros(8192, dtype=torch.bool)
    continuation[31] = True
    # The literal one-piece word and the complete two-piece predicate differ.
    return PredicateReader(keys, torch.tensor([2, 2, 1, 3, 1, 1]), centers, continuation).to(device)


def check_visibility(device):
    table = reader(device)
    src, source, within = inputs(device)
    q = torch.tensor([[40, 30, 31, 3]], device=device)
    visible = torch.tensor(
        [[[1, 1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 0], [0, 1, 1, 1]]], dtype=torch.bool, device=device
    )
    selected = table(q, src, visible, source, within)
    assert selected.nonzero().tolist() == [[0, 0, 0]]
    # Same lexical match elsewhere cannot create an anchor or cross fact boundaries.
    within[:, 0, 2] = False
    assert not table(q, src, visible, source, within).any()


def test_complete_words_only_and_no_future_visibility():
    check_visibility("cpu")


@pytest.mark.gpu
def test_cuda_v419_complete_words():
    check_visibility("cuda")


def test_literal_precedence_ties_and_unknowns():
    table = reader()
    src, source, within = inputs("cpu")
    mask = torch.ones(1, 1, 3, dtype=torch.bool)
    for word in (23, 99):
        assert not table(torch.tensor([[40, word, 3]]), src, mask, source, within).any()
    table.centers[1] = table.centers[0]
    exact = table(torch.tensor([[40, 21, 3]]), src, mask, source, within)
    assert exact.nonzero().tolist() == [[0, 0, 4]]
    assert not table(torch.tensor([[40, 22, 3]]), src, mask, source, within).any()


def test_invalid_or_oversized_tables_rejected():
    t = reader().state_dict()
    for bad in (
        {"index": t["index"].flip(0)},
        {"families": t["families"] * 0},
        {"centers": t["centers"] * torch.nan},
        {"continuation": torch.ones(8)},
    ):
        with pytest.raises(ValueError):
            PredicateReader(**{**t, **bad})
    m = scratch("BACA", gain=0.125, design=V418()).eval()
    from dev_slm_liquid.semantics import bind

    bind(m, language(), "stories")
    with pytest.raises(ValueError, match="budget"):
        bundle_v419.install(m, {**t, "families": t["families"] * 4000, "centers": torch.ones(12000, WIDTH)})


def test_portable_bundle_metadata_and_weights(tmp_path):
    m = scratch("BACA", seed=1701, gain=0.125, design=V418()).eval()
    lang = language()
    base = dict(
        schema=bundle_v418.SCHEMA,
        seed=1701,
        weights=m.state_dict(),
        tokenizer=bundle_v418.TOKENIZER,
        backbone=_fingerprint(m),
        language=lang,
    )
    from dev_slm_liquid.semantics import bind

    base["entries"] = bind(m, lang, "stories")["inference_entries"]
    base["fingerprint"] = _fingerprint(m)
    tensors = fit(ToyTokenizer(), lang)
    entries = bundle_v419.install(m, tensors)
    data = dict(
        schema=bundle_v419.SCHEMA,
        mode="stories",
        baseline=base,
        entries=entries,
        predicates=tensors,
        fingerprint=_fingerprint(m),
        source=lang["stats"]["fingerprint"],
    )
    path = tmp_path / "v419.pt"
    torch.save(data, path)
    restored = bundle_v419.load_bundle(path)
    assert _fingerprint(restored) == _fingerprint(m)
    assert not hasattr(bundle_v418.restore_bundle(base).cell.binding.walk, "predicates")
    assert entries == base["entries"] + sum(t.numel() for t in tensors.values())
    with pytest.raises(ValueError):
        bundle_v419.load_bundle(path, control=True)
    for bad in (
        dict(entries=2_500_000),
        dict(fingerprint="changed"),
        dict(schema="v418"),
        dict(source="wrong"),
        dict(predicates={**tensors, "centers": tensors["centers"] + 0.01}),
    ):
        torch.save({**data, **bad}, path)
        with pytest.raises(ValueError):
            bundle_v419.load_bundle(path)


@pytest.mark.parametrize("depth", ["direct", "composed"])
def test_factorial_worlds_keep_semantics_and_counterfactuals(depth):
    for record, query in product(forms(RECORDS).values(), forms(QUERIES["own_notice"]).values()):
        cols = panel(depth, record, query)
        assert len(cols) == 4 and all(len(c) == COUNT for c in cols)
        with pytest.raises(ValueError):
            validate_facts(cols[0])
        for rows in zip(*cols, strict=True):
            assert rows[0].records == rows[1].records != rows[2].records == rows[3].records
            assert rows[0].answer == rows[3].answer != rows[1].answer == rows[2].answer
            for row in rows:
                words = row.prompt.split()
                i = next(i for i, w in enumerate(words) if w in query)
                relations = {(r.split()[1], r.split()[2]): r.split()[-1][:-1] for r in row.records}
                expected = relations[words[i - 1], record[query.index(words[i])]]
                if depth == "composed":
                    expected = relations[expected, "is"]
                assert row.answer == expected


@pytest.mark.parametrize("reverse", [True, False])
def test_scorecard_validates_all_tenses_and_world_bounds(reverse):
    from dev_slm_liquid.report_v419 import check_tense, summarize

    names = forms(RECORDS)
    keys = list(names) if reverse else [f"{a}/{b}" for a, b in product(names, repeat=2)]
    rows = {
        f"{family}/{depth}": {"cells": dict.fromkeys(keys, COUNT), "all": COUNT}
        for depth in ("direct", "composed")
        for family in QUERIES
    }
    check_tense(rows, reverse)
    section = "reverse" if reverse else "tense"
    totals = summarize([{section: rows}] * 3)
    assert totals[section]["keep_watch/direct"] == {"correct": COUNT * 3 * len(keys), "all": COUNT * 3}
    row = rows["own_notice/direct"]
    row["all"] = COUNT - 1
    with pytest.raises(ValueError):
        check_tense(rows, reverse)
    row["cells"].pop(keys[0])
    with pytest.raises(ValueError):
        check_tense(rows, reverse)


def test_reverse_uses_different_worlds_and_keeps_depth():
    from dev_slm_liquid.score_v419 import REVERSE_START, START

    assert REVERSE_START >= START + COUNT
    cols = panel("composed", ("owned", "notices"), ("has", "saw"), start=REVERSE_START)
    for rows in zip(*cols, strict=True):
        assert " has is" in rows[0].prompt and " saw is" in rows[1].prompt
        assert any(" owned " in r for r in rows[0].records)
        assert rows[0].answer == rows[3].answer != rows[2].answer
        with pytest.raises(ValueError):
            validate_facts(rows)
