"""CPU tests for counterbalancing, fixed reads and joint attribution."""

from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v69f_eval import selections
from dev_slm_liquid.v69f_panels import audit, generate
from dev_slm_liquid.v69f_rules import VIEWS, decide, design, effects, votes


def test_matched_prompts_and_common_reads():
    rings = torch.arange(12).reshape(4, 3)
    held = torch.arange(20, 120)
    data, y, pos = generate(rings.tolist(), 12, held.tolist(), design()["seed"])
    audit(data, y, pos, rings, 12, held)
    common = data["common"]
    reads = selections(common, pos)
    for name, mask in reads.items():
        n = 1 if name == "one" else 3
        assert torch.equal(mask.sum(1), torch.ones(2400))
        assert (mask[mask > 0] == 1 / n).all()
        chosen = common[:, 0:60:5][mask[:, 3:60:5] > 0].view(-1, n)
        visible = data[name][:, 0:60:5].gather(1, pos[:, :n])
        assert torch.equal(chosen.sort(1).values, visible.sort(1).values)
    bad = pos.clone()
    bad[0, 1] = bad[0, 0]
    with pytest.raises(ValueError):
        selections(common, bad)
    with pytest.raises(ValueError):
        audit(data, y, bad, rings, 12, held)


def test_component_gates_and_symmetry():
    d = effects(dict(one=30, repeat=40, two=44, three=60))
    assert d == dict(total=30, repetition=10, diversity=20, second=4, third=16)
    assert votes(d, 10)["diversity_dominant"] and votes(d, 10)["shared"]
    assert not votes(dict(d, diversity=19, total=29), 10)["diversity_dominant"]
    assert votes(dict(d, diversity=10, repetition=20), 10)["repetition_dominant"]
    assert not votes(dict(d, total=9, diversity=20, repetition=-11), 10)["diversity_dominant"]


def test_same_seeds_both_ages_all_views():
    gates = design()["gates"]
    high = effects(dict(one=30, repeat=31, two=45, three=60))
    low = effects(dict(one=30, repeat=30, two=30, three=30))
    trace = {age: {v: high for v in VIEWS} for age in ("2208", "2304")}
    rows = {str(i): deepcopy(trace) for i in range(12)}
    for i in range(4):
        rows[str(i)]["2304"][VIEWS[i % 3]] = low
        result = decide(rows, gates)
        assert (result["conclusion"] == "diversity_dominant") == (i < 3)
        assert len(result["passes"]["joint"]["total"]) == 11 - i
    assert all(len(result["passes"][v]["total"]) >= 9 for v in VIEWS)
