"""Falsify incorrect optimizer exchanges and verify the archived common-stream design."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68b_eval import CHECKS
from dev_slm_liquid.v68b_train import END, LAST, NEW, SEEDS, START, STEPS
from dev_slm_liquid.v68c_eval import REPEAT, validate
from dev_slm_liquid.v68c_train import ARMS, FIRST, MOMENTS, PRIOR, fingerprints, intervene, named_state


def fixture(value, reverse=False):
    core = nn.Module()
    base = nn.Module()
    base.step = nn.Sequential(nn.Linear(3, 2), nn.SiLU(), nn.Linear(2, 2))
    matcher = nn.Linear(2, 1)
    if reverse:
        core.match = matcher
    core.base = base
    core.match = matcher
    state = torch.optim.AdamW(core.parameters()).state_dict()
    for i, p in enumerate(core.parameters()):
        state["state"][i] = dict(
            step=torch.tensor(float(START)),
            exp_avg=torch.full_like(p, value + i),
            exp_avg_sq=torch.full_like(p, value**2 + i),
        )
    return core, state


@pytest.mark.parametrize("arm", ARMS)
def test_fork_changes_both_moments_by_name_without_mutating_inputs(arm):
    a, own = fixture(1)
    b, donor = fixture(10, reverse=True)
    initial = fingerprints(a, own), fingerprints(b, donor)
    new = intervene(a, own, b, donor, arm)
    assert new["param_groups"] == own["param_groups"]
    for name, entry in named_state(a, new).items():
        assert entry["step"] == START
        for key in MOMENTS:
            if arm == "cleared" or (arm == "first_cleared" and name in FIRST):
                assert not entry[key].any()
            elif arm == "exchanged":
                assert torch.equal(entry[key], named_state(b, donor)[name][key])
            else:
                assert torch.equal(entry[key], named_state(a, own)[name][key])
            entry[key].add_(1)
    assert initial == (fingerprints(a, own), fingerprints(b, donor))


def test_refuse_misaligned_slots_and_counter_reset():
    a, own = fixture(2)
    b, donor = fixture(3)
    drift = deepcopy(donor)
    drift["state"][0]["step"].zero_()
    with pytest.raises(ValueError, match="AdamW step"):
        intervene(a, own, b, drift, "exchanged")
    donor["state"][0]["exp_avg_sq"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Slot drift"):
        intervene(a, own, b, donor, "exchanged")


def test_refuse_a_changed_continuation_or_preserved_replay():
    stream = torch.arange(LAST)
    info = dict(
        seed=6301,
        arm="preserved",
        window=digest(stream[START:END]),
        suffix=digest(stream[END:]),
        hashes={str(k): k for k in STEPS},
        targets=1812480,
    )
    validate(info, 6301, "preserved", stream, info)
    for part in ("window", "suffix", "targets"):
        with pytest.raises(ValueError, match="Unmatched"):
            validate({**info, part: 0}, 6301, "preserved", stream, info)
    prior = deepcopy(info)
    prior["hashes"]["1440"] = -1
    with pytest.raises(ValueError, match="Changed history"):
        validate(info, 6301, "preserved", stream, prior)


def test_scorecard_covers_both_seeds_with_one_stream_and_archived_controls():
    card = read(Path("reports/bi_liquid_v68c.json"))
    old = read(PRIOR)
    repeat = read(REPEAT)
    assert card["stream"] == NEW and card["prompts"] == old["prompts"] and card["labels"] == old["labels"]
    assert card["reassigned"] == repeat["prompts"]
    slots, records = card["moments"], card["records"]
    assert set(records) == set(map(str, SEEDS))
    assert len({(r["window"], r["suffix"]) for arms in records.values() for r in arms.values()}) == 1
    for seed, other in (SEEDS, SEEDS[::-1]):
        s = str(seed)
        own, zero = slots[f"{seed}.preserved"], slots[f"{seed}.cleared"]
        assert zero == slots[f"{other}.cleared"]
        assert slots[f"{seed}.exchanged"] == slots[f"{other}.preserved"]
        assert slots[f"{seed}.first_cleared"] == {k: zero[k] if k in FIRST else v for k, v in own.items()}
        arms = records[s]
        prior = old["records"][s]["independent"]
        assert set(arms) == set(ARMS)
        assert len({r["hashes"]["1440"] for r in arms.values()}) == 4
        for arm, info in arms.items():
            assert info["arm"] == arm and info["seed"] == seed and info["targets"] == 1812480
            assert info["hashes"]["1344"] == prior["hashes"]["1344"]
            assert info["trace"]["1344"] == arms["preserved"]["trace"]["1344"]
            assert tuple(map(int, info["hashes"])) == tuple(map(int, info["trace"])) == STEPS
            for k, row in info["trace"].items():
                if int(k) in CHECKS:
                    assert row["unit"]["full"]["prefers_negative"] == row["prefers_negative"]
                if arm == "preserved" and int(k) <= END:
                    assert info["hashes"][k] == prior["hashes"][k]
                    for key in ("native", "corrected", "D", "first", "aligned"):
                        assert row[key] == prior["trace"][k][key]
        assert arms["preserved"]["trace"]["1440"]["reassigned"] == repeat["records"][s]["independent"]["1440"]
