"""Protocol checks for the v6.3 zero-update matcher and input-gain diagnostics."""

from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule
from dev_slm_liquid.balance_report import LIVE
from dev_slm_liquid.context_attention import Attentive
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_audit import HISTORY, half
from dev_slm_liquid.v63_gain import AUDIT, SETTINGS, FixedGain, passes, path, rank, summary
from dev_slm_liquid.v63_matcher import (
    ARMS,
    LENGTHS,
    PAIRS,
    TARGETS,
    build,
    check_arm,
    cue_gap,
    optimizer,
    project_temperature,
    set_rates,
)
from dev_slm_liquid.v63_retention import compare
from dev_slm_liquid.v63_trace import observe
from dev_slm_liquid.wheel_pool import PooledCore


def test_matcher_reinitialization_preserves_parent_and_seed_pairing():
    parent = fixture().requires_grad_(False)
    wheel = PooledCore()
    initial = _fingerprint(wheel)
    rng = torch.random.get_rng_state()
    a, b, c = [build(parent, wheel, 6301, k) for k in ARMS]
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert _fingerprint(a) == _fingerprint(b)
    assert _fingerprint(c.core.match) == _fingerprint(a.core.match)
    assert _fingerprint(build(parent, wheel, 6302, "control").core.match) != _fingerprint(a.core.match)
    assert a.core.base is not wheel and _fingerprint(a.core.base) == initial == _fingerprint(wheel)
    assert set(c.core.state_dict()) - set(a.core.state_dict()) == {"temperature"}
    assert "temperature" not in a.core.state_dict()


def test_temperature_floor_live_gradient_and_diagnostic():
    parent = fixture().requires_grad_(False)
    model = build(parent, PooledCore(), 6301, "temperature")
    ids = torch.arange(24, 48).view(2, 12)
    before, p = observe(model, ids)
    core = model.core
    assert core.match_scale().item() == 6
    assert torch.autograd.grad(core.match_scale(), core.temperature)[0].item() == 1
    with torch.no_grad():
        core.temperature.fill_(4.0)
        assert core.match_scale().item() == 6
        project_temperature(core)
        assert core.temperature.item() == 6
        core.temperature.fill_(12.0)
    after, q = observe(model, ids)
    assert not torch.equal(before, after)
    torch.testing.assert_close(q, p.square() / p.square().sum(-1, keepdim=True))


@pytest.mark.parametrize("arm", ARMS)
def test_rate_groups_during_warmup_plateau_and_decay(arm):
    core = Attentive(PooledCore(), learn_temperature=arm == "temperature")
    opt = optimizer(core, arm)
    ps = [p for g in opt.param_groups for p in g["params"]]
    assert len(ps) == len(set(ps)) and set(ps) == set(core.parameters())
    for n in set(LENGTHS.values()):
        schedule = WSDSchedule(n, 24, 96)
        for step in (0, 23, 24, n - 96, n - 1):
            set_rates(opt, schedule, step)
            for name, p in core.named_parameters():
                group = next(g for g in opt.param_groups if any(t is p for t in g["params"]))
                boost = arm == "optimizer" and name in ("match.weight", "base.write.weight")
                expected = 0.002 if boost else 0.001
                assert group["lr"] == pytest.approx(expected * schedule.lr_multiplier(step))
                assert group["weight_decay"] == (0 if boost or name == "temperature" else 0.01)
    assert not opt.state


def test_dry_run_manifest_and_protected_pairing():
    card = read(Path("reports/bi_liquid_v63_matcher.json"))
    assert card["optimizer_steps"] == 0 and card["stages"] == LENGTHS
    assert card["planned_targets_per_fit"] == TARGETS == 8_699_904
    assert len(set(card["matchers"].values())) == 6
    assert set(card["parents"]) == set(map(str, PAIRS))
    for parent, seeds in PAIRS.items():
        row = card["parents"][str(parent)]
        assert set(row["paired"]) == set(map(str, seeds))
        assert set(row["cross"]) == set(card["matchers"])
        for data in row["paired"].values():
            assert data["streams"].keys() == data["probes"].keys() == LENGTHS.keys()
            assert all(p["temperature_grad"] != 0 for p in data["probes"].values())


@pytest.mark.gpu
def test_first_batch_probe_does_not_update_weights():
    parent = fixture().requires_grad_(False)
    wheel = PooledCore()
    rows = {"rehearsal": torch.randint(16, 100, (128, 2, 12))}
    reference = {}
    for arm in ARMS:
        model = build(parent, wheel, 6301, arm)
        before = _fingerprint(model)
        check_arm(model, arm, rows, reference)
        assert _fingerprint(model) == before


def test_inference_gain_endpoints_and_thresholds():
    system = Context6.build(fixture(), "depth")
    assert path(system, 8) is system.neural
    ids = torch.arange(24, 48).view(2, 12)
    with torch.no_grad():
        expected = half(system).forward_hidden(ids, num_loops=2)[0]
        assert torch.equal(expected, path(system, 4).forward_hidden(ids, num_loops=2)[0])
    assert FixedGain(5)(ids) == 0.625
    with pytest.raises(ValueError):
        FixedGain(9)
    threshold = dict(hits=21873, nll=2.8, groups=21, reordered=162, wheels=420)
    assert passes(threshold)
    for key in threshold:
        miss = threshold.copy()
        miss[key] += 0.001 if key == "nll" else -1
        assert not passes(miss) and rank(miss) < rank(threshold)


def test_cue_gap_uses_cue_end_before_each_outcome():
    ids = torch.zeros(1, 63, 2)
    ids[0, -1, 0] = 1
    ids[0, 2:60:5, 0] = -1
    ids[0, 2:60:20, 0] = 1
    mask = torch.arange(12)[None, :] % 4 == 0
    assert cue_gap(ids, mask) == 2


def test_selection_and_common_gain_across_all_seeds():
    audit = read(AUDIT)["seeds"]
    card = read(Path("reports/bi_liquid_v63_gain.json"))
    totals = {}
    for arm, n, g in SETTINGS:
        key = f"{arm}_{n}_{g}"
        if g in (4, 8):
            suffix = "_half" if g == 4 else ""
            rows = [x["scores"][f"{arm}{suffix}_{n}"] for x in audit.values()]
        else:
            assert card["intermediate"][key].keys() == audit.keys()
            rows = list(card["intermediate"][key].values())
        totals[key] = summary(rows)
    assert totals == card["totals"]
    choice = max(totals, key=lambda k: rank(totals[k]))
    assert choice == card["selected"]
    assert passes(totals[choice]) == card["passed"]
    assert card["matched"]["key"] == "control_" + choice.split("_", 1)[1]
    assert card["matched"]["rows"].keys() == audit.keys()
    assert all(row["before"] == row["after"] == LIVE for row in card["checks"].values())
    for by_seed in card["reserve"]["scores"].values():
        assert by_seed.keys() == audit.keys()
        assert all(len(r["solved"]) == 8 for r in by_seed.values())
    assert card["reserve"]["story"] != read(HISTORY)["confirmation"]["story"]
    assert card["reserve"]["orders"] != read(HISTORY)["confirmation"]["orders"]


def test_retention_keys_include_permutation_and_seed():
    before = dict(solved=[1, 2], followup=dict(solved=[[1], [2]] + [[]] * 6))
    after = dict(solved=[1, 3], followup=dict(solved=[[2], [1]] + [[]] * 6))
    assert compare(before, after) == dict(groups=dict(kept=1, lost=1, added=1), reorders=dict(kept=0, lost=2, added=2))
    gain = read(Path("reports/bi_liquid_v63_gain.json"))
    trace = read(Path("reports/bi_liquid_v63_retention.json"))
    prior = read(HISTORY)["seeds"]
    key = trace["selected"]
    assert key == gain["selected"] and trace["seeds"].keys() == prior.keys()
    for seed, row in trace["seeds"].items():
        assert row["source"] == prior[seed]["depth"]["source"]
        assert row["changes"][key] == compare(row["parent"], gain["intermediate"][key][seed])
        for name in ("3M", "6M", "depth"):
            other = prior[seed][name]
            assert row["changes"][name] == compare(
                row["parent"], dict(solved=other["solved"], followup=other["orders"])
            )
