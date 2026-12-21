"""Verify the curriculum switch, Core freeze and shared paired evaluator."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.interaction_train import streams
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_train import UPDATES, mix
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v64_curriculum import curriculum, games
from dev_slm_liquid.v66_eval import score_checkpoint
from dev_slm_liquid.v67_eval import verify_plan
from dev_slm_liquid.v67_train import ARMS, CONTROL, ORIGINAL, SWITCH, phase_streams, transition

REPORT = Path("reports/bi_liquid_v67.json")


def paired_stream():
    tok = Words()
    train, held = torch.arange(1000, 2000), torch.arange(2000, 2100)
    text = torch.full((768, 32, 60), 3000)
    # Use the original paired game stream, before cue substitution.
    rows = mix(streams(tok, 6503)["agreement"], text)[:18]
    variants, _ = curriculum(tok, rows, 6503, train, held)
    return rows, variants["remap"]


def test_curricula_preserve_prefix_stories_wheels_and_both_halves_of_each_pair():
    rows, mapped = paired_stream()
    before = rows.clone(), mapped.clone()
    arms = phase_streams(rows, mapped, 6301, 6)
    assert set(arms) == {CONTROL, *ARMS}
    assert torch.equal(rows, before[0]) and torch.equal(mapped, before[1])
    assert torch.equal(arms["early"], arms["protected"])
    assert torch.equal(arms["early"][6:], rows[6:])
    assert torch.equal(arms[CONTROL], mapped)
    active = torch.arange(len(rows)) % 6 < 4
    for arm, batch in arms.items():
        assert torch.equal(batch[:6], mapped[:6])
        assert torch.equal(batch[:, 16:], rows[:, 16:])
        assert torch.equal(batch[~active], rows[~active])
        changed = (games(batch) != games(rows)).any(dim=(-1, -2))
        assert torch.equal(changed[:, :, 0], changed[:, :, 1])
        changed = changed[:, :, 0]
        assert torch.equal(games(batch)[changed], games(mapped)[changed])
        assert changed[:6].sum() == 16
        assert changed[6:].sum() == {CONTROL: 32, "early": 0, "reduced": 16, "protected": 0}[arm]
    assert torch.equal(arms["reduced"], phase_streams(rows, mapped, 6301, 6)["reduced"])
    assert not torch.equal(arms["reduced"], phase_streams(rows, mapped, 6302, 6)["reduced"])


def test_corrupt_curricula_and_incomplete_phase_fail():
    rows, mapped = paired_stream()
    with pytest.raises(ValueError, match="Incomplete"):
        phase_streams(rows, mapped, 6301, 5)
    mapped[0, 16, 0] += 1
    with pytest.raises(ValueError, match="Story drift"):
        phase_streams(rows, mapped, 6301, 6)
    mapped[0, 16, 0] -= 1
    # Break one pair, irrespective of which pairs the random design selected.
    pair = (games(rows)[0] != games(mapped)[0]).any(dim=(-1, -2, -3)).nonzero()[0, 0]
    games(mapped)[0, pair, 0] = games(rows)[0, pair, 0]
    with pytest.raises(ValueError, match="Split opposite"):
        phase_streams(rows, mapped, 6301, 6)


@pytest.mark.parametrize("arm", ARMS)
def test_transition_preserves_adam_state_and_freezes_only_the_protected_core(arm):
    model = torch.nn.Module()
    model.core = torch.nn.Linear(3, 3)
    model.input_block = torch.nn.Linear(3, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.eye(3)

    def step():
        model.core(model.input_block(x)).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    step()
    with pytest.raises(ValueError, match="Shared"):
        transition(model, arm, "wrong")
    inp = _fingerprint(model.input_block)
    core = transition(model, arm, _fingerprint(model))
    assert all(p.requires_grad == (arm != "protected") for p in model.core.parameters())
    step()
    assert (_fingerprint(model.core) == core) == (arm == "protected")
    assert _fingerprint(model.input_block) != inp
    assert opt.state[model.input_block.weight]["step"] == 2
    assert opt.state[model.core.weight]["step"] == (1 if arm == "protected" else 2)


def test_retention_uses_corresponding_arm_and_question_group():
    base = path(Context6.build(fixture(), "depth"), 5).eval()
    panels = {key: None for key in ("held", "new", "fresh", "familiar")}
    win = torch.arange(300) < 3
    masks = {(mode, key): win.roll(1 if mode == "gated" else 2) for mode in ("gated", "native") for key in panels}
    result = dict(words=24, pairs=12, groups=3, match=0.1)
    with (
        patch("torch.nn.Module.cuda", lambda self: self),
        patch("dev_slm_liquid.v66_eval.measure", return_value={"corrected": {}, "aligned": 0.0}),
        patch("dev_slm_liquid.v66_eval.corrected", return_value={}),
        patch("dev_slm_liquid.v66_eval.evaluate", return_value=({}, {})),
        patch("dev_slm_liquid.v66_eval.scores", return_value={}),
        patch("dev_slm_liquid.v66_eval.probe", return_value=(result, win)),
    ):
        row, solved = score_checkpoint(base, "fp", (), panels, None, None, masks)
    assert row["native"]["held"]["lost"] == row["native"]["held"]["gained"] == 2
    assert row["gated"]["held"]["lost"] == row["gated"]["held"]["gained"] == 1
    assert set(solved) == set(masks)


def test_study_is_paired_with_the_original_panel_and_each_control():
    card, old = read(REPORT), read(ORIGINAL)
    verify_plan(card["plan"], old)
    for k in ("prompts", "labels", "depth", "input_gain", "fresh_pool", "fresh_seed"):
        assert card[k] == old[k]
    assert set(card["records"]) == set(old["records"])
    for seed, record in card["records"].items():
        prev = old["records"][seed]
        arms = record["arms"]
        assert record["reader"] == prev["reader"] and int(seed) == record["seed"]
        assert set(arms) == {CONTROL, *ARMS} and len({r["fingerprint"] for r in arms.values()}) == 4
        baseline = prev["steps"][str(UPDATES)]
        prefix = prev["steps"][str(SWITCH)]
        for arm, row in arms.items():
            assert 0 <= row["aligned"] <= 1 and 0 <= row["mass"] <= 1
            if arm == CONTROL:
                assert row["fingerprint"] == baseline["fingerprint"]
                assert row["corrected"] == baseline["corrected"]
            for key in ("native", "gated"):
                if arm == CONTROL:
                    assert row[key]["standard"] == baseline[key]["standard"]
                for panel in card["prompts"]:
                    result = row[key][panel]
                    before = prefix[key][panel]
                    prior = baseline[key][panel]
                    assert result["groups"] == prior["groups"] - result["lost"] + result["gained"]
                    assert 0 <= result["retained"] <= min(before["groups"], result["groups"])
                    assert 0 <= 8 * result["groups"] <= 2 * result["pairs"] <= result["words"] <= 2400
                    if arm == CONTROL:
                        assert result["retained"] == before["groups"] - before["gained"]
                        assert all(result[k] == v for k, v in prior.items())


def test_plan_rejects_story_or_prefix_mismatch():
    old = read(ORIGINAL)
    plan = read(REPORT)["plan"]
    plan["plans"][0]["stories"] = "different"
    with pytest.raises(ValueError, match="Different story"):
        verify_plan(plan, old)
    plan["plans"][0]["stories"] = plan["plans"][1]["stories"]
    plan["plans"][0]["prefix"] = "different"
    with pytest.raises(ValueError, match="Plan drift"):
        verify_plan(plan, old)
