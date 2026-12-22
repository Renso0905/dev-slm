"""Frozen v6.9 decisions on constructed trajectories."""

import pytest

from dev_slm_liquid.v69_rules import decisions, paired, passes, reliability, wilson
from dev_slm_liquid.v69_train import ARMS, design

SPEC = design()


def test_zero_discordance_and_exact_tail():
    rule = SPEC["improvement"]
    assert paired(0, 0, rule) == dict(wins=0, losses=0, net=0, p=1.0, improved=False)
    assert not paired(4, 0, rule)["improved"]
    assert paired(5, 0, rule)["p"] == 1 / 32
    assert not paired(6, 1, rule)["improved"]
    assert paired(7, 1, rule)["improved"] and paired(7, 1, rule)["p"] == 9 / 256
    assert not paired(1, 7, rule)["improved"]
    assert wilson(0, 12)[0] == 0 and wilson(12, 12)[1] == 1


def test_reliability_requires_every_reader():
    r = SPEC["reliability"]
    assert reliability(dict(a=4, b=3, c=2), r)["reliable"]
    assert not reliability(dict(a=4, b=4, c=1), r)["reliable"]
    assert not reliability(dict(a=3, b=3, c=2), r)["reliable"]


def row(ok=True):
    return dict(
        corrected=dict(groups=35), aligned=0.8, D=0.01 if ok else 0, native=dict(groups=1), reversed=dict(groups=0)
    )


def fake(control, fade):
    records = {}
    for i, pair in enumerate(SPEC["pairs"]):
        traces = {"prefix": {"672": row()}}
        for arm, n in zip(ARMS, (control, fade), strict=True):
            trace = {str(t): row(t != 2208 or i < n) for t in SPEC["evaluation"][1:]}
            trace["2304"]["reassigned"] = row()
            traces[arm] = trace
        records[str(pair["seed"])] = traces
    return records


@pytest.mark.parametrize(
    ("a", "b", "reliable", "improved"),
    [(0, 9, True, True), (9, 9, True, False), (1, 8, False, True), (4, 1, False, False)],
)
def test_two_screens(a, b, reliable, improved):
    d = decisions(fake(a, b), SPEC)
    assert d["arms"]["fade"]["total"] == b
    assert d["arms"]["fade"]["trace"]["2304"]["passing"] == 12
    assert d["arms"]["fade"]["reliable"] == reliable
    assert d["comparison"]["improved"] == improved
    assert d["reliable_induction"] == (improved and reliable)


def test_no_peak_substitution_or_invalid_data():
    rule = SPEC["behavior"]
    assert passes(row(), rule)
    assert not passes(dict(row(), aligned=0.799999), rule)
    assert not passes(dict(row(), corrected=dict(groups=34)), rule)
    x = fake(0, 12)
    x["690101"]["fade"]["2304"]["D"] = 0
    assert decisions(x, SPEC)["arms"]["fade"]["total"] == 11
    x["690102"]["fade"]["2208"]["D"] = float("nan")
    with pytest.raises(ValueError):
        decisions(x, SPEC)
    x.pop("690102")
    with pytest.raises(ValueError, match="Incomplete pairs"):
        decisions(x, SPEC)
