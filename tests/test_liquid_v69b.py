"""Separate acquisition, later onset, retention and the two independent decision screens."""

import pytest

from dev_slm_liquid.v69b_eval import classify, decisions
from dev_slm_liquid.v69b_train import design

SPEC = design()


def trace(*ages):
    def row(ok):
        return dict(corrected=dict(groups=35), native=dict(groups=0), reversed=dict(groups=0), D=int(ok), aligned=0.8)

    rows = {str(t): row(t in ages) for t in SPEC["evaluation"]}
    rows["2304"]["reassigned"] = row(True)
    return rows


def test_timing():
    assert classify(trace(), SPEC) == dict(first=None, acquired=False, sustained=False, three=False)
    assert classify(trace(1920, 2112, 2208), SPEC) == dict(first=1920, acquired=True, sustained=False, three=False)
    assert classify(trace(2112, 2208, 2304), SPEC) == dict(first=2112, acquired=False, sustained=True, three=True)
    assert classify(trace(672, 2208, 2304), SPEC) == dict(first=672, acquired=True, sustained=True, three=False)


def records(delayed, early):
    return {
        str(p["seed"]): dict(
            delayed=trace(1152, 2208, 2304) if i < delayed else trace(1920),
            early=trace(1536, 2112, 2208, 2304) if i < early else trace(2304),
        )
        for i, p in enumerate(SPEC["pairs"])
    }


def test_acquisition_is_secondary():
    d = decisions(records(3, 9), SPEC)
    assert d["acquisition"] == dict(early_only=0, delayed_only=3)
    assert d["arms"]["early"]["first_after_withdrawal"] == 3
    assert d["arms"]["early"]["three_checkpoints"] == 9
    assert d["arms"]["delayed"]["retained"] == 3
    assert d["comparison"]["p"] == 1 / 64 and d["reliable_improvement"]
    assert not decisions(records(5, 9), SPEC)["reliable_improvement"]
    assert not decisions(records(1, 8), SPEC)["reliable_improvement"]
    assert decisions(records(9, 1), SPEC)["comparison"]["losses"] == 8


def test_missing_or_invalid_age():
    x = records(2, 10)
    x["691101"]["delayed"].pop("672")
    with pytest.raises(ValueError, match="Incomplete trace"):
        decisions(x, SPEC)
    x = records(2, 10)
    x["691101"]["early"]["1152"]["D"] = float("nan")
    with pytest.raises(ValueError):
        decisions(x, SPEC)
