"""Check the bidirectional 6302 experiment and isolation of each frozen receiver."""

from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v65_align import adapt, base_digest
from dev_slm_liquid.v65_transplant import GATE, SEEDS, donors, transplant, variants


def test_every_receiver_gets_own_control_first_and_both_directions_are_covered():
    assert SEEDS == tuple(range(6301, 6307))
    assert all(donors(s)[0] == s for s in SEEDS)
    pairs = [(r, d) for r in SEEDS for d in donors(r)[1:]]
    assert len(pairs) == 10
    assert set(pairs) == {(r, d) for r in SEEDS for d in SEEDS if (r == 6302) != (d == 6302)}
    with pytest.raises(ValueError, match="Unknown receiver"):
        donors(1701)


def test_transplant_is_frozen_and_isolated():
    base = path(Context6.build(fixture(), "depth"), 5).eval()
    before = _fingerprint(base)
    signed = torch.tensor([0.1, -0.2, 0.3, 0.4])
    own = adapt(base, "gated")
    with torch.no_grad():
        own.core.adapter.signed.copy_(signed)
    model = transplant(base, signed)
    signed.zero_()
    assert all(not p.requires_grad for p in model.parameters())
    assert model.core.gate.enabled and not model.training
    assert _fingerprint(model) == _fingerprint(own)
    assert base_digest(model) == _fingerprint(base) == before
    x = questions()[0][:2, :30]
    with torch.no_grad():
        h = model.forward_hidden(x, num_loops=4)[0]
        assert torch.equal(h, own.forward_hidden(x, num_loops=4)[0])
        assert not torch.equal(h, base.forward_hidden(x, num_loops=4)[0])


@pytest.mark.parametrize(
    "bad", [torch.zeros(3), torch.zeros(4, 1), torch.full((4,), float("nan")), torch.ones(4).half()]
)
def test_invalid_vectors_are_rejected(bad):
    with pytest.raises(ValueError, match="Invalid weights"):
        transplant(None, bad)


def test_swaps_are_complementary_and_leave_sources_intact():
    vectors = {6301: torch.tensor([1.0, 2.0, 3.0, 4.0]), 6302: torch.tensor([5.0, 6.0, 7.0, 8.0])}
    rows = {(d, part): v.tolist() for d, part, v in variants(6301, vectors, True)}
    assert rows == {
        (6301, "all"): [1, 2, 3, 4],
        (6301, "pair_only"): [0, 2, 0, 0],
        (6301, "without_pair"): [1, 0, 3, 4],
        (6302, "pair"): [1, 6, 3, 4],
        (6302, "rest"): [5, 2, 7, 8],
    }
    assert vectors[6301].tolist() == [1, 2, 3, 4]
    assert vectors[6302].tolist() == [5, 6, 7, 8]


@pytest.mark.parametrize("partial", [False, True])
def test_scorecards_cover_all_directions_and_replay_controls(partial):
    suffix = "_partial" if partial else ""
    card = read(Path(f"reports/bi_liquid_v65_transplant{suffix}.json"))
    gate = read(GATE)
    assert card["prompts"] == gate["prompts"] and card["labels"] == gate["labels"]
    refs = {row["seed"]: row for row in gate["records"].values()}
    vectors = {s: torch.tensor(r["gated"]["info"]["signed"]) for s, r in refs.items()}
    rows = card["records"]
    assert len(rows) == (38 if partial else 16)
    for receiver in SEEDS:
        control = refs[receiver]["gated"]
        source = card["sources"][str(receiver)]
        assert source["source"] == refs[receiver]["source"]
        assert source["adapter"] == control["info"]["fingerprint"]
        assert source["signed"] == control["info"]["signed"]
        for donor, part, vector in variants(receiver, vectors, partial):
            name = f"r{receiver}.d{donor}" + (f".{part}" if partial else "")
            row = rows[name]
            assert (row["receiver"], row["donor"]) == (receiver, donor)
            if partial:
                assert row["signed"] == vector.tolist()
                assert ("standard" in row) == (part == "pair_only")
            elif donor == receiver:
                assert row["standard"] == control["standard"]
            for panel in ("familiar", "held", "reordered", "new"):
                score = row[panel]
                assert score["groups"] == control[panel]["groups"] - score["lost"] + score["gained"]
                if receiver == donor and part == "all":
                    assert all(score[k] == control[panel][k] for k in ("words", "pairs", "groups"))
                if not partial:
                    assert sum(score["by_alphabet"]) == score["groups"]


def test_transplant_results_match_reported_group_changes():
    full = read(Path("reports/bi_liquid_v65_transplant.json"))["records"]
    partial = read(Path("reports/bi_liquid_v65_transplant_partial.json"))["records"]
    for peer in donors(6302)[1:]:
        for panel in ("held", "reordered", "new"):
            forward = full[f"r{peer}.d6302"][panel]
            assert forward["lost"] == forward["gained"] == 0
            assert full[f"r6302.d{peer}"][panel]["groups"] == 0
            assert partial[f"r6302.d{peer}.pair"][panel]["groups"] == 0
            assert partial[f"r6302.d{peer}.rest"][panel]["groups"] > full["r6302.d6302"][panel]["groups"]
    isolated = [row for row in partial.values() if row["part"] == "pair_only"]
    assert all(row["familiar"]["lost"] == 0 for row in isolated)
    assert [sum(row[p]["groups"] for row in isolated) for p in ("familiar", "held", "reordered", "new")] == [
        1519,
        28,
        30,
        31,
    ]
