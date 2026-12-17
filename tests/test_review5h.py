"""Trace the review boundary with a frozen, untrained replica and synthetic reductions."""

import json

import pytest

from dev_slm.eval import development_review as dr
from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.development import Pilot, apply_review, initial, plan_update, restore, ticket
from dev_slm.train.trainer import build_model_from_tier


@pytest.mark.parametrize(
    "later,expected", [(912, "advance_one_level"), (800, "below_threshold"), (None, "provisional")]
)
def test_calibrated_review_after_restart(later, expected, monkeypatch):
    net = build_model_from_tier("m3", Pilot().tier).eval()
    snapshot = _fingerprint(net)
    calls = []

    def sample(reader, address, i, d, n, paired=True):
        calls.append((address, i, d, n, paired))
        if paired:
            return dict(families=64, difficulty=d, names=[52, 64], wording=[45, 64])
        wins = {1024: 973, 64: 54, 960: later}[n]
        return {"names": None if wins is None else [wins, n]}

    monkeypatch.setattr(dr, "measure", sample)
    monkeypatch.setattr(dr, "LibraryReader", lambda *a, **kw: object())
    state = initial()
    for u in range(1, 306):
        plan_update(state)
        if u == 100:
            apply_review(state, dr.review(net, None, state), snapshot)
        if u in (200, 300):
            apply_review(state, dict(**ticket(state, snapshot), results={}, retention={}), snapshot)
    # Symbols has one eligible pass and two intervening unselected reviews.
    apply_review(state, dr.review(net, None, state), snapshot)
    assert state["skills"][0]["baselines"][0]["score"]["complete"] == 973
    assert [c[3] for c in calls if not c[4]] == [1024]
    baseline = next(c[0] for c in calls if not c[4])
    for _ in range(306, 400):
        plan_update(state)
    saved = json.dumps(state)
    plan = plan_update(state)
    calls.clear()
    a = dr.review(net, None, state)
    before = calls.copy()
    calls.clear()
    replay = restore(json.loads(saved))
    assert plan_update(replay) == plan
    b = dr.review(net, None, replay)
    assert a == b and calls == before
    assert [c[3] for c in calls if not c[4] and c[1] == 0] == [64, 960]
    assert len({baseline, *[c[0] for c in calls]}) == 1 + len(calls)
    for target, result in ((state, a), (replay, b)):
        apply_review(target, result, snapshot)
        assert target["skills"][3]["reason"] == expected
    assert state == replay and _fingerprint(net) == snapshot
