"""Causality and isolation checks for the signed-read adapters."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.efficiency import vocabulary_loss
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v65_align import ARMS, CROSS, adapt, base_digest, practice, similarity, suffix_reads
from dev_slm_liquid.v65_align_eval import validate
from dev_slm_liquid.v65_suffix_check import omit_pair


def test_lags_compare_only_available_tokens():
    z = torch.randn(2, 7, 5)
    for lag in range(4):
        actual = similarity(z, lag)
        expected = torch.zeros_like(actual)
        for i in range(lag, z.size(1)):
            for j in range(lag + 1, z.size(1)):
                expected[:, i, j] = (z[:, i - lag] * z[:, j - 1 - lag]).sum(-1)
        torch.testing.assert_close(actual, expected)


def test_causal_suffix_reads_match_a_sequential_lookup():
    seq = [3, 1, 2, 3, 1, 2, 4, 4, 4, 4, 3, 1, 2, 3, 1, 2]
    ids = torch.tensor([seq])
    raw = torch.linspace(-0.45, 0.45, len(seq))[None, :, None]
    writes = raw.flip(1)
    length = torch.arange(1, len(seq) + 1).view(1, -1, 1)
    weights = torch.tensor([[0.25, 0.1], [-0.4, -0.85], [0.13, 0.5], [0.7, 0.2]])
    expected = raw.clone()
    for i in range(len(seq)):
        for n, (weight, value) in enumerate(weights, 1):
            follow = [j for j in range(n, i + 1) if seq[j - n : j] == seq[i + 1 - n : i + 1]]
            if follow:
                observed = ((i + 1) ** 0.5 * writes[0, follow].mean()).tanh()
                expected[0, i] += raw[0, i] * weight + value * observed
    torch.testing.assert_close(suffix_reads(ids, writes, length, raw, weights), expected)


@pytest.mark.parametrize(
    ("arm", "count"), [("gain", 193), ("route", 4), ("joint", 197), ("suffix", 8), ("open", 4), ("gated", 4)]
)
def test_only_adapter_updates_and_keeps_prefix_causal(arm, count):
    base = path(Context6.build(fixture(), "depth"), 5)
    before = _fingerprint(base)
    model = adapt(base, arm)
    learn = model.core.adapter
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    assert set(learn.parameters()) == {p for p in model.parameters() if p.requires_grad}
    x = questions()[0][:2, :30]
    h = model.forward_hidden(x[:, :-1], num_loops=4)[0]
    assert torch.equal(h, base.forward_hidden(x[:, :-1], num_loops=4)[0])
    opt = torch.optim.Adam(learn.parameters(), lr=0.01)
    loss = vocabulary_loss(model, h, x[:, 1:], 0)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in learn.parameters())
    opt.step()
    assert base_digest(model) == before == _fingerprint(base)
    altered = x.clone()
    altered[:, 17:] += 200
    a, b = (model.forward_hidden(t, num_loops=4)[0] for t in (x, altered))
    torch.testing.assert_close(a[:, :17], b[:, :17])
    assert not torch.equal(a[:, 17:], b[:, 17:])


def test_training_preserves_opposite_plays_and_excludes_reserved_words():
    tok = Words()
    stories = torch.full((768, 32, 60), 3000)
    train = torch.arange(1000, 2000)
    held = torch.arange(2000, 2100)
    with patch("dev_slm_liquid.v65_align.STEPS", 12):
        batch, stats = practice(tok, stories, train, held)
    assert (batch[:, 16:] == 3000).all() and not torch.isin(batch, held).any()
    assert stats["conditional_pairs"] == 64 and stats["remapped_pairs"] == 32
    moves = batch[torch.arange(12) % 6 < 4, :16].reshape(-1, 2, 12, 5)
    assert torch.equal(moves[:, 0, :, :3], moves[:, 1, :, :3])
    assert (moves[:, 0, :, 3] != moves[:, 1, :, 3]).all()
    assert torch.isin(moves[..., 1:3], train).all(dim=(1, 2, 3)).sum() == 32


def test_ablation_changes_only_two_token_coefficients():
    base = path(Context6.build(fixture(), "depth"), 5)
    model = adapt(base, "suffix")
    with torch.no_grad():
        model.core.adapter.mix.fill_(1)
    omit_pair(model)
    assert model.core.adapter.mix.tolist() == [[1, 1], [0, 0], [1, 1], [1, 1]]
    assert _fingerprint(base) == base_digest(model)


def test_archived_results_cover_four_pairings_and_two_additional_readers():
    original = read(CROSS)
    first = read(Path("reports/bi_liquid_v65_align.json"))
    check = read(Path("reports/bi_liquid_v65_suffix.json"))
    replication = read(Path("reports/bi_liquid_v65_replication.json"))
    assert first["practice"]["stream"] == replication["stream"]
    assert check["pool"] == replication["pool"]
    assert check["prompts"] != first["prompts"]["archive"][1]
    assert set(original["records"]) == set(first["records"]) == set(check["records"])
    for key, row in first["records"].items():
        assert set(row) == {"base", *ARMS, "suffix"}
        ref = original["records"][key]["remap"]
        validate(row["base"], ref)
        for arm in (*ARMS, "suffix"):
            assert row[arm]["info"]["source"] == ref["fingerprint"]
        assert row["suffix"]["held"] == check["records"][key]["suffix"]["held"]
        for panel in ("held", "new"):
            assert check["records"][key]["without_pair"][panel]["groups"] == 0
    assert sorted((r["reader"], r["seed"]) for r in replication["records"].values()) == [
        (1702, 6303),
        (1702, 6304),
        (1703, 6305),
        (1703, 6306),
    ]
    for row in replication["records"].values():
        for name in ("base", "suffix", "without_pair"):
            for panel in ("held", "new", "reordered", "familiar"):
                probe = row[name][panel]
                assert sum(probe["by_alphabet"]) == probe["groups"]
                assert 8 * probe["groups"] <= 2 * probe["pairs"] <= probe["words"] <= 2400
