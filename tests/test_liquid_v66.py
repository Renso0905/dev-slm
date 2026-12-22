"""Matched short continuations and reserved cue comparisons."""

from pathlib import Path

import pytest
import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule
from dev_slm_liquid.context_fit import training_schedule
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_train import UPDATES
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v64_curriculum import cues
from dev_slm_liquid.v64_eval import prompts
from dev_slm_liquid.v65_evidence import measure
from dev_slm_liquid.v65_seed import directions, rearrange
from dev_slm_liquid.v66_eval import EVIDENCE, FRESH_SEED, corrected, unseen, verify
from dev_slm_liquid.v66_train import GAIN, PRIMARY, SHORT
from dev_slm_liquid.wheels import symbols

REPORT = Path("reports/bi_liquid_v66.json")


def test_prefix_keeps_the_long_schedule_and_default_training_keeps_decay():
    stop = max(SHORT)
    prefix = training_schedule(stop, UPDATES)
    original = WSDSchedule(UPDATES, 24, 96)
    assert all(prefix.lr_multiplier(i) == original.lr_multiplier(i) for i in range(stop))
    short = training_schedule(stop)
    assert short == WSDSchedule(stop, 24, 96)
    assert short.lr_multiplier(stop - 1) < prefix.lr_multiplier(stop - 1)
    with pytest.raises(ValueError, match="Schedule ends"):
        training_schedule(UPDATES, stop)


def test_last_word_pool_cannot_contain_prior_game_cues():
    ranked = list(range(1000, 2304))
    pools = (torch.arange(1000, 2000), torch.arange(2000, 2100), torch.arange(2100, 2200))
    assert unseen(ranked, *pools).tolist() == list(range(2200, 2300))
    for invalid in (ranked[:-5], ranked[:1200] + [1001] + ranked[1201:], ranked[:1200] + [2201] + ranked[1201:]):
        with pytest.raises(ValueError, match="fresh pool"):
            unseen(invalid, *pools)


def test_new_assignments_keep_targets_and_opposite_moves_paired():
    tok = Words()
    x, y = prompts(tok, torch.arange(1000, 2000), torch.arange(2000, 2100))
    source = cues(tok)[:4]
    words = torch.arange(2200, 2300)
    old, prior = rearrange(x["original"], source, words)
    assert torch.equal(prior, rearrange(x["original"], source, words, seed=6502)[1])
    shuffled, renamed = rearrange(x["original"], source, words, seed=FRESH_SEED)
    assert not torch.equal(old, shuffled)
    assert (torch.isin(renamed, words).sum(1) == 26).all()
    assert not (renamed == y[:, None]).any()
    rings = symbols(tok)[0]
    assert torch.equal(directions(renamed, rings), directions(x["original"], rings))


def test_fast_corrected_counts_reproduce_full_probe_without_changing_model():
    m = path(Context6.build(fixture(), "depth"), 5).eval()
    x, y = questions()
    before = _fingerprint(m)
    expected = measure(m, x, y, torch.tensor([1.0, -1.0] * 4))
    assert corrected(m, x, y) == expected["corrected"]
    assert _fingerprint(m) == before


def test_archived_run_contains_all_five_checkpoints_for_each_original_seed():
    card = read(REPORT)
    expected = (*SHORT, UPDATES)
    assert card["plan"] == dict(steps=list(expected), primary=PRIMARY, gain=GAIN, seeds=[list(p) for p in PLAN])
    assert card["fresh_seed"] == FRESH_SEED
    assert len(set(card["prompts"].values())) == 4
    gate = read(Path("reports/bi_liquid_v65_gate.json"))
    assert card["labels"] == gate["labels"]
    for key in ("held", "familiar", "new"):
        assert card["prompts"][key] == gate["prompts"][key]
    assert len(card["records"]) == 6
    old = read(EVIDENCE)
    for reader, seed in PLAN:
        record = card["records"][str(seed)]
        assert (reader, seed) == (record["reader"], record["seed"])
        steps = record["steps"]
        assert set(map(int, steps)) == set(expected)
        assert len({r["fingerprint"] for r in steps.values()}) == len(expected)
        full = steps[str(UPDATES)]
        base = next(row for row in gate["records"].values() if row["seed"] == seed)
        assert full["fingerprint"] == base["source"]
        assert full["native"]["standard"] == base["base"]["standard"]
        for step, row in steps.items():
            verify(row, seed, int(step), old)
            assert 0 <= row["mass"] <= 1 and 0 <= row["aligned"] <= 1
            for arm in ("native", "gated"):
                for panel in card["prompts"]:
                    now, prev = row[arm][panel], full[arm][panel]
                    assert now["groups"] == prev["groups"] + now["gained"] - now["lost"]
                    assert 0 <= 8 * now["groups"] <= 2 * now["pairs"] <= now["words"] <= 2400


def test_main_comparison_separates_the_discovery_seed():
    records = read(REPORT)["records"]
    comparison = [
        (record["steps"][str(PRIMARY)]["gated"], record["steps"][str(UPDATES)]["gated"])
        for seed, record in records.items()
        if seed != "6302"
    ]
    assert len(comparison) == 5
    assert all(early["held"]["words"] > late["held"]["words"] for early, late in comparison)
    assert all(early["standard"]["hits"] < late["standard"]["hits"] for early, late in comparison)
    for rows, groups, words in (([a for a, _ in comparison], 5, 6526), ([b for _, b in comparison], 1, 4674)):
        assert sum(r["held"]["groups"] for r in rows) == groups
        assert sum(r["held"]["words"] for r in rows) == words
    focus = records["6302"]["steps"]
    assert [focus[str(step)]["gated"]["held"]["groups"] for step in (PRIMARY, UPDATES)] == [48, 25]
