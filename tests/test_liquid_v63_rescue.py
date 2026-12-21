"""Coverage of the upstream experiment's seed pairing, fit and gates."""

from copy import deepcopy

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.balance_report import LIVE
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_matcher import ARMS, LENGTHS, PAIRS, TARGETS, build
from dev_slm_liquid.v63_rescue import EVERY, PIN, assignments, fit_stage, snapshot
from dev_slm_liquid.v63_rescue_report import aggregate, compact, retained
from dev_slm_liquid.wheel_pool import PooledCore


def test_fixed_seed_pairs_and_counterbalanced_order():
    plan = list(assignments())
    assert {(p, s) for p, s, _ in plan} == {(p, s) for p, seeds in PAIRS.items() for s in seeds}
    assert len(plan) == 6 and TARGETS == 8_699_904
    for _, _, order in plan:
        assert sorted(order) == sorted(ARMS)
    for index in range(3):
        assert sorted(order[index] for _, _, order in plan) == sorted(ARMS * 2)


def test_gate_requires_both_stages_above_threshold():
    assert not retained(0.4, 0.41)
    assert not retained(0.51, 0.39)
    assert retained(0.401, 0.401)


def test_summary_requires_complete_traces_and_paired_streams():
    pin = read(PIN)
    p = pin["parents"]["1701"]
    fit = p["paired"]["6301"]
    stages = {}
    offset = 0
    for name, n in LENGTHS.items():
        traces = [dict(step=offset + k, match=0.45, match_scale=6) for k in range(EVERY, n + 1, EVERY)]
        stages[name] = dict(traces=traces, fingerprint=name, seconds=1, peak_bytes=1)
        offset += n
    row = dict(
        parent=1701,
        seed=6301,
        arm="control",
        initial=fit["start"],
        paired=fit["start"],
        streams=fit["streams"].copy(),
        before=LIVE,
        after=LIVE,
        targets=TARGETS,
        step_zero=p["cross"]["6301"],
        stages=stages,
        score=dict(solved=[2], exact=[], wheels=141, followup=dict(solved=[[2]] * 8, fresh=dict(correct=30, nll=5))),
    )

    def check(record):
        return compact(record, 1701, 6301, "control", pin)

    parsed = check(row)
    assert parsed["retained"] and parsed["first_above_40"] == 96
    assert aggregate([parsed]) == dict(retained=1, groups=1, reorders=8, wheels=141, story_hits=30, story_nll=5)
    for field in ("paired", "before", "targets", "streams", "seed"):
        corrupt = deepcopy(row)
        corrupt[field] = None
        with pytest.raises(ValueError):
            check(corrupt)
    row["stages"]["formats"]["traces"].pop()
    with pytest.raises(ValueError, match="Missing probe"):
        check(row)


@pytest.mark.gpu
@pytest.mark.parametrize("arm", ARMS)
def test_stage_steps_only_core_and_reloads(arm, tmp_path):
    parent = fixture().requires_grad_(False)
    model = build(parent, PooledCore(), 6301, arm)
    reader, start = _fingerprint(parent), _fingerprint(model)
    model.cuda()
    gen = torch.Generator().manual_seed(53)
    rows = torch.randint(16, 100, (2 * EVERY, 2, 10), generator=gen).cuda()
    midpoint = []

    def probe(step, loss):
        assert all(p.grad is None for p in model.parameters())
        assert torch.isfinite(torch.tensor(loss))
        model.eval()
        return step

    checkpoints = fit_stage(model, rows, arm, probe, lambda: midpoint.append(True))
    assert checkpoints == [96, 192] and midpoint == [True]
    assert not model.training and _fingerprint(parent) == reader
    assert float(torch.as_tensor(model.core.match_scale()).detach()) >= 6
    file = tmp_path / "stage.pt"
    fp = snapshot(model, file)
    assert fp != start
    assert _fingerprint(model.cpu()) == fp
    with pytest.raises(FileExistsError):
        snapshot(model, file)
