"""Synthetic counterfactuals exercise thresholds and the joint decision."""

from copy import deepcopy
from pathlib import Path

import pytest

from dev_slm_liquid.v68j_train import codes
from dev_slm_liquid.v68k_eval import check_records, grid
from dev_slm_liquid.v68k_rules import behavior, contrast, decisions, response, summarize
from dev_slm_liquid.v68k_train import design, locked, validate

SPEC, OLD, _ = design()


def test_record_and_fork_integrity():
    pair = OLD["pairs"]["early"]
    old = locked(Path("reports/bi_liquid_v68j.json"), SPEC["v68j"]["scores"])["pairs"]["early"]["records"]
    control = design()[2]["trees"]["early"]
    records, nodes = {}, {}
    for key, _ in grid(pair):
        ref = key[0] + key[2:]
        records[key] = deepcopy(old[ref])
        nodes[key] = deepcopy(control[ref])
        if len(key) == 4:
            nodes[key]["parent"]["moments"] = control[key[1]]["child"]["moments"]
    assert sum(map(len, records.values())) == 98
    validate(nodes, control)
    check_records(pair, records, old)
    nodes["0100"]["parent"]["moments"] = control["0"]["child"]["moments"]
    with pytest.raises(ValueError, match="Hybrid"):
        validate(nodes, control)
    records["01000"]["2304"]["D"] = float("nan")
    with pytest.raises(ValueError):
        check_records(pair, records, old)
    records["11001"]["2304"]["corrected"]["groups"] = 0
    with pytest.raises(ValueError, match="J control"):
        check_records(pair, records, old)


def test_cutoffs_and_direction():
    y = {"00": 1, "01": 1.15, "10": 1.35, "11": 1.5}
    assert contrast(y, SPEC)["carrier"] == "weights"
    assert contrast({k[::-1]: v for k, v in y.items()}, SPEC)["carrier"] == "moments"
    assert contrast(dict(y, **{"01": 1.15000005}), SPEC)["carrier"] is None
    assert contrast(dict(y, **{"11": 1.49999995}), SPEC)["ratios"] is None
    row = contrast(dict(y, **{"10": 1.75}), SPEC)
    assert row["ratios"]["weights"]["recovery"] == 1.5
    assert row["effects"] == dict(weights=0.55, moments=-0.05, interaction=-0.4)
    with pytest.raises(ValueError):
        contrast({}, SPEC)


@pytest.mark.parametrize("n", [2, 3])
def test_all_suffixes_in_denominator(n):
    rows = {k: int(k[0]) for k in codes(n + 2)}
    for suffix in codes(n)[: 2**n // 4]:
        rows["11" + suffix] = 0
    assert response(rows, n, SPEC)["carrier"] == "weights"
    rows["11" + "1" * n] = 0
    assert response(rows, n, SPEC)["carrier"] is None
    rows.pop("00" + "0" * n)
    with pytest.raises(ValueError):
        response(rows, n, SPEC)


def test_behavior_and_agreement():
    assert behavior(dict.fromkeys(codes(2), True)) is None
    assert behavior({k: k == "11" for k in codes(2)}) is None
    pair = OLD["pairs"]["early"]
    records = {k: {str(pair["end"]): dict(fixed={"11": int(k[1])})} for k in codes(4)}
    for k in codes(5):
        records[k] = {
            age: dict(
                fixed={"11": int(k[0])},
                corrected=dict(groups=35),
                aligned=0.8,
                D=1 if k[0] == "1" or age == "2304" else 0,
            )
            for age in ("2208", "2304")
        }
    stats = summarize(records, pair, SPEC)
    result = decisions(dict(early=stats, late=stats))
    assert result == dict(window="moments", late="weights", behavior="weights", readiness="weights")
    for k in codes(5):
        records[k]["2208"]["D"] = int(k[1])
    other = summarize(records, pair, SPEC)
    assert other["behavior"]["carrier"] == "moments"
    assert decisions(dict(early=other, late=other))["readiness"] is None
    assert decisions(dict(early=stats, late=other))["behavior"] is None
    with pytest.raises(ValueError):
        decisions(dict(early=stats))
