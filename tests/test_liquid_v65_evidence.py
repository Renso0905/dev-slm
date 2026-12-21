"""Evidence orientation, response and trajectory checks."""

from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v63_matcher import LENGTHS
from dev_slm_liquid.v65_cross import HISTORY
from dev_slm_liquid.v65_evidence import coding, evidence, measure
from dev_slm_liquid.v65_evidence_report import cross
from dev_slm_liquid.v65_seed import ARCHIVE

REPORT = Path("reports/bi_liquid_v65_evidence.json")


def test_direction_order_and_signed_read_are_distinct():
    direction = torch.tensor([1.0, -1.0, -1.0, 1.0])
    shift = torch.tensor([0.0, 0.0, 3.0, 3.0])
    values = (shift - direction)[:, None].expand(-1, 3)
    stats = coding(values, direction, -direction)
    assert stats["ordered"] == 1 and stats["flips"] == 0.5
    assert stats["negative"] == stats["aligned"] == 0.75
    assert stats["prefers_negative"] == 1
    assert coding(values, direction, direction)["aligned"] == 0.25
    with pytest.raises(ValueError, match="Unpaired direction"):
        coding(values, direction.abs(), direction)


def test_normalization_uses_only_the_twelve_visible_outcome_writes():
    v = torch.full((2, 63), 1000.0)
    v[:, 3:60:5] = torch.arange(12).float()
    mask = torch.zeros(2, 12, dtype=torch.bool)
    mask[:, [1, 5, 10]] = True
    selected, signal = evidence(v, mask)
    assert selected.tolist() == [[1.0, 5.0, 10.0]] * 2
    _, changed = evidence(3 * v + 17, mask)
    torch.testing.assert_close(signal, changed, atol=1e-6, rtol=1e-5)
    assert not evidence(torch.ones_like(v), mask)[1].any()
    mask[1, 3] = True
    with pytest.raises(ValueError, match="Expected three"):
        evidence(v, mask)


def test_diagnostic_never_changes_model_and_labels_do_not_define_writes():
    model = path(Context6.build(fixture(), "depth"), 5).eval()
    before = _fingerprint(model)
    x, y = questions()
    sign = torch.tensor([1.0, -1.0] * 4)
    result = measure(model, x[:8], y[:8], sign, True)
    swapped = measure(model, x[:8], y[:8].view(4, 2).flip(1).flatten(), sign)
    for key in ("negative", "ordered", "flips", "individual", "forward", "backward"):
        assert result[key] == swapped[key]
    assert result["aligned"] + swapped["aligned"] == pytest.approx(1.0)
    assert _fingerprint(model) == before


def test_crossing_identical_models_reproduces_every_score():
    model = path(Context6.build(fixture(), "depth"), 5).eval()
    x, y = questions()
    expected = measure(model, x, y, torch.tensor([1.0, -1.0] * 4))["corrected"]
    rows = cross({"early": model, "late": model}, x, y)
    assert len(rows) == 8 and all(row == expected for row in rows.values())
    assert not model.core.base.write._forward_pre_hooks


def test_trajectories_are_complete_and_agree_with_archived_scores():
    card = read(REPORT)
    old = read(HISTORY)["records"]
    ref = read(ARCHIVE)
    assert card["prompts"] == ref["prompts"] and card["labels"] == ref["labels"]
    assert len(card["records"]) == 6
    for reader, seed in PLAN:
        row = card["records"][str(seed)]
        assert (row["reader"], row["seed"]) == (reader, seed)
        assert list(map(int, row["early"])) == list(range(0, 2305, 96))
        assert set(row["stages"]) == {*LENGTHS, "control", "copy", "both", "remap"}
        for stage, data in row["stages"].items():
            scores = old[stage][str(seed)]["archive"]["scores"]
            for key, prior in (("natural", "natural"), ("corrected", "oracle")):
                assert all(v == scores[prior][k] for k, v in data[key].items())
        assert row["early"]["2304"]["corrected"] == row["stages"]["rehearsal"]["corrected"]


def test_focus_replays_meet_at_the_same_boundaries():
    card = read(REPORT)
    focus = card["records"]["6302"]
    assert list(map(int, card["fine"])) == list(range(1344, 1441, 4))
    assert list(map(int, card["remap"])) == list(range(0, 1537, 96))
    for key, step in (("early", "1344"), ("late", "1440")):
        assert card["fine"][step] == focus["early"][step]
        assert card["swaps"][".".join([key] * 3)] == card["fine"][step]["corrected"]
    for step, stage in (("0", "balanced"), ("1536", "remap")):
        row = card["remap"][step]
        ref = focus["stages"][stage]
        assert row["corrected"] == ref["corrected"] and row["native"] == ref["natural"]
    assert card["remap"]["1536"]["gated"] == focus["stages"]["remap"]["positive"]["held"]
