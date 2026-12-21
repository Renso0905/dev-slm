"""Check the seed investigation independently of the archived CUDA checkpoints."""

from pathlib import Path

import pytest
import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6 import BACA6
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v63_matcher import LENGTHS
from dev_slm_liquid.v64_curriculum import cues
from dev_slm_liquid.v64_eval import CONDITIONS, prompts
from dev_slm_liquid.v65 import decode, intervene
from dev_slm_liquid.v65_panels import routes, twin
from dev_slm_liquid.v65_routing import coding, weights, wheel_axis
from dev_slm_liquid.v65_seed import ARCHIVE, capture, cases, directions, orientation, rearrange, verify
from dev_slm_liquid.wheels import symbols


def test_visible_direction_and_rearrangement_preserve_all_questions():
    tok = Words()
    rings = symbols(tok)[0]
    held = torch.arange(2100, 2200)
    x, target = prompts(tok, torch.arange(1000, 2000), held)
    familiar, novel = rearrange(x["original"], cues(tok)[:4], held)
    steps = directions(x["original"], rings)
    index = torch.zeros(100, dtype=torch.long)
    index[rings] = torch.arange(3)
    assert torch.equal((index[target] - index[familiar[:, -3]]) % 3, steps % 3)
    assert torch.equal(steps, -twin(steps))
    for old, new in ((x["original"], familiar), (x["held"], novel)):
        assert torch.equal(directions(new, rings), steps)
        assert len(torch.unique(torch.cat((old, new)), dim=0)) == 4800
        assert not (new == target[:, None]).any()
    assert ((novel != familiar).sum(1) == 26).all()
    assert torch.equal(novel[::2, -3:], novel[1::2, -3:])
    failed = familiar.clone()
    failed[0, 3:60:5] = failed[0, 0:60:5]
    with pytest.raises(ValueError, match="Unexpected demonstration"):
        directions(failed, rings)


def test_attention_mass_and_response_convention():
    x = torch.zeros(8, 63, dtype=torch.long)
    x[:, 16:60:5] = 1
    p = torch.arange(1, 64, dtype=torch.float32).expand(8, -1)
    p = p / p.sum(1, keepdim=True)
    routes_by_kind = weights(x, p)
    selected = routes_by_kind["within_only"]
    assert torch.equal(selected + routes_by_kind["rest"], p)
    assert (selected[:, 3:60:5] > 0).equal(routes(x)[0])
    for key in ("normalized", "equal_with_rest", "oracle"):
        torch.testing.assert_close(routes_by_kind[key].sum(1), torch.ones(8))
    torch.testing.assert_close(selected.sum(1), routes_by_kind["equal_only"].sum(1))
    assert not torch.equal(routes_by_kind["normalized"], routes_by_kind["oracle"])
    sign = torch.tensor([-1.0, 1.0] * 4)
    key = torch.arange(4).repeat_interleave(2)
    c = sign * torch.tensor([1, 1, -1, -1, 1, 1, -1, -1])
    assert orientation(-sign, sign) == -1
    assert torch.equal(wheel_axis(c, sign, key) * sign, c)
    plus = c[:, None].expand(-1, 3)
    result = coding(c, sign, plus, -plus, key)
    assert result["by_key"]["writer"] == [1, 0, 1, 0]
    assert result["positive"] == 0.5 and result["aligned"] == result["reverses"] == 1
    assert coding(-c, sign, plus, -plus, key)["aligned"] == 0


@torch.no_grad()
def test_ancestor_widening_and_intervention_targets():
    small = BACA6.build(fixture(), "3M")
    model = path(Context6.expand(small, "depth"), 5)
    before = _fingerprint(model)
    x = torch.randint(10, 50, (8, 63))
    x[:, 1:60:5] = torch.arange(12) % 4
    x[:, 2:60:5] = 0
    x[:, -2:] = 0
    held = capture(model, x)
    friendly = capture(model, x + 1)
    actual = small.neural.embedder.project_logits(small.neural.forward_hidden(x, num_loops=4)[0][:, -1])
    torch.testing.assert_close(decode(model, held[0]), actual, atol=2e-5, rtol=1e-5)
    unit = torch.ones(8)
    supplied = {k: (p, q, c) for k, p, q, c in cases(held, friendly, unit, {6302: -unit}, True)}
    assert supplied["query"][0] is held[0] and supplied["query"][1] is friendly[1]
    assert supplied["prefix"][0] is friendly[0] and supplied["prefix"][1] is held[1]
    assert supplied["query"][2] is supplied["prefix"][2] is held[-1]
    assert torch.equal(supplied["from_6302"][2], -unit)
    torch.testing.assert_close(
        intervene(model, *supplied["read_query"]), intervene(model, held[0], friendly[1], friendly[2])
    )
    assert _fingerprint(model) == before


def test_paired_archive_and_transfer_results():
    old = read(ARCHIVE)
    report = read(Path("reports/bi_liquid_v65_seed.json"))
    route = read(Path("reports/bi_liquid_v65_routing.json"))
    assert report["labels"] == old["labels"]
    assert report["prompts"]["archive"] == [old["prompts"][k] for k in ("original", "held")]
    rows = report["records"]
    assert set(rows) == {*LENGTHS, *CONDITIONS}
    for stage, trials in rows.items():
        assert sorted((r["reader"], int(k)) for k, r in trials.items()) == sorted(PLAN)
        if stage in CONDITIONS:
            for ref in old["records"][stage]:
                trial = trials[str(ref["seed"])]
                assert trial["fingerprint"] == ref["fingerprint"]
                verify(trial["archive"], ref)
    for k, trial in rows["remap"].items():
        for mode in ("natural", "oracle"):
            assert route[k]["scores"][mode]["groups"] == trial["archive"]["scores"][mode]["groups"]
    assert [rows["remap"]["6302"][k]["scores"]["oracle"]["groups"] for k in ("archive", "reordered")] == [142, 155]
    assert rows["remap"]["6305"]["archive"]["scores"]["from_6302"]["groups"] == 170
