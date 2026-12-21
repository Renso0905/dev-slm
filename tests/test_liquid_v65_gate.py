"""Confidence gating uses only visible tokens and the frozen matcher's attention."""

from pathlib import Path

import pytest
import torch

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v65_align import BRANCHES, CLOSED, FULL, ConfidenceGate, continuations, signed_branch
from dev_slm_liquid.v65_gate_eval import paired
from dev_slm_liquid.v65_seed import ARCHIVE


def test_gate_interpolates_only_when_evidence_exists():
    mask = torch.tensor([[[0.0, 1.0]]]).expand(5, 1, 2).clone()
    mask[-1].zero_()
    support = torch.tensor([0.01, 0.20, 0.30, 0.41, 0.0])
    p = torch.stack((1 - support, support), -1)[:, None]
    torch.testing.assert_close(ConfidenceGate(True)(p, mask).flatten(), torch.tensor([1.0, 1.0, 0.5, 0.0, 0.0]))
    torch.testing.assert_close(ConfidenceGate(False)(p, mask).flatten(), torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0]))


@pytest.mark.parametrize("enabled", [False, True])
def test_signed_read_is_separate_and_never_uses_future_continuations(enabled):
    ids = torch.tensor([[4, 5, 6, 4, 5, 7, 4, 5, 6]])
    writes = torch.arange(9).float().view(1, 9, 1) / 10
    length = torch.arange(1, 10).view(1, 9, 1)
    p = torch.ones(1, 9, 9).tril() / length
    mask = list(continuations(ids))[1]
    assert mask[0, 7].nonzero().flatten().tolist() == [2, 5]
    w = torch.tensor([0.0, -2.0, 0.0, 0.0])
    delta = signed_branch(ids, writes, length, p, w, ConfidenceGate(enabled))
    assert not delta[0, :4].any()
    # Two continuations receive one eighth of the native mass each.
    expected = -2 * torch.tanh(torch.tensor(8**0.5 * 0.35))
    torch.testing.assert_close(delta[0, 7, 0], expected * (0.75 if enabled else 1.0))
    p[:, 7] = 0
    p[:, 7, 2] = 1
    delta = signed_branch(ids, writes, length, p, w, ConfidenceGate(enabled))
    torch.testing.assert_close(delta[0, 7, 0], expected * (0 if enabled else 1))


def test_paired_preservation_counts_offsetting_group_changes():
    before = torch.arange(300) < 50
    after = before.roll(3)
    assert paired(before, after) == dict(lost=3, gained=3)


def test_gate_scorecard_is_balanced_and_paired():
    card = read(Path("reports/bi_liquid_v65_gate.json"))
    swapped = read(Path("reports/bi_liquid_v65_switch.json"))
    assert swapped["records"].keys() == card["records"].keys()
    assert all(swapped[k] == v for k, v in card.items() if k != "records")
    original = read(ARCHIVE)
    first = read(Path("reports/bi_liquid_v65_align.json"))
    assert card["practice"] == first["practice"]
    assert card["full"] == FULL and card["closed"] == CLOSED
    assert card["labels"] == original["labels"]
    assert card["prompts"]["new"] == read(Path("reports/bi_liquid_v65_suffix.json"))["prompts"]
    assert card["prompts"]["reordered"] == first["prompts"]["reordered"][1]
    rows = list(card["records"].values())
    assert len(rows) == 6 and {(r["reader"], r["seed"]) for r in rows} == set(PLAN)
    sources = {r["seed"]: r["fingerprint"] for r in original["records"]["remap"]}
    for row in rows:
        for arm in BRANCHES:
            info = row[arm]["info"]
            assert info["source"] == row["source"] == sources[row["seed"]]
            assert info["arm"] == arm and info["parameters"] == len(info["signed"]) == 4
            for panel in ("familiar", "held", "reordered", "new"):
                old, new = row["base"][panel], row[arm][panel]
                assert new["groups"] == sum(new["by_alphabet"]) == old["groups"] + new["gained"] - new["lost"]
                assert new["match"] == old["match"]
                assert 0 <= new["closed"] + new["full"] <= 2400
                assert 0 <= new["mean_gate"] <= 1
                if arm == "open":
                    assert new["full"] == 2400


def test_reported_gate_tradeoff():
    card = read(Path("reports/bi_liquid_v65_gate.json"))
    switched = read(Path("reports/bi_liquid_v65_switch.json"))
    panels = ("familiar", "held", "reordered", "new")
    for data, arm, totals in (
        (card, "base", [1505, 1, 2, 0]),
        (card, "suffix", [1465, 17, 20, 22]),
        (card, "open", [1487, 18, 21, 25]),
        (card, "gated", [1512, 24, 25, 26]),
        (switched, "open", [1508, 19, 21, 25]),
        (switched, "gated", [1464, 25, 25, 26]),
    ):
        rows = data["records"].values()
        assert [sum(r[arm][p]["groups"] for r in rows) for p in panels] == totals
    rows = card["records"].values()
    assert all(r["gated"]["familiar"]["lost"] == 0 for r in rows)
    assert [r["seed"] for r in rows if r["gated"]["held"]["gained"]] == [6302]
