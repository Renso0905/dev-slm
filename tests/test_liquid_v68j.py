"""Counterfactual signs, attribution, age weighting and frozen replay checks."""

from copy import deepcopy
from pathlib import Path

import pytest

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68h import identity
from dev_slm_liquid.v68i_rules import reciprocal
from dev_slm_liquid.v68j_eval import check, grid
from dev_slm_liquid.v68j_rules import contrast, decisions, metrics, passes, summarize
from dev_slm_liquid.v68j_train import LOCK, PRIOR, codes, plan, sources


def test_grid_and_two_age_followups():
    for pair in plan()["pairs"].values():
        obs = dict(grid(pair))
        assert len(obs) == 26 and sum(map(len, obs.values())) == 50
        assert obs["0"] == (pair["start"],)
        assert obs["101"] == (pair["start"] + 96, pair["end"])
        assert obs["1011"] == (2208, 2304)


def test_joint_interaction_and_strict_control_identity():
    row = dict(
        D=1,
        aligned=0.8,
        corrected=dict(groups=35),
        reversed={},
        native={},
        fixed={"00": 0.25, "01": 0.5, "10": 1, "11": 2},
    )
    assert metrics(row) == dict(S=2, J=0.75, gain=1.75, D=1)
    check(row, deepcopy(row))
    assert passes(row)
    for k, v in dict(D=0, aligned=0.79999, corrected=dict(groups=34)).items():
        other = {**row, k: v}
        assert not passes(other)
        with pytest.raises(ValueError):
            check(row, other)


def test_half_unit_and_sign_screen_requires_both_pairs():
    rows = {k: dict(S=0) for k in codes(3)}
    for k in ("100", "101", "110"):
        rows[k]["S"] = 1
    rows["111"]["S"] = -1
    result = contrast(rows, 0)
    assert result["direction"] == 1 and result["mean"]["S"] == 0.5 and result["positive"] == 3
    rows["111"]["S"] = -1.0000001
    assert contrast(rows, 0)["direction"] == 0
    rows["111"]["S"] = 0
    rows["100"]["S"] = 0
    assert contrast(rows, 0)["direction"] == 0
    rows.pop("011")
    with pytest.raises(ValueError):
        contrast(rows, 0)


def test_factor_isolation_and_behavior_transitions():
    pair = plan()["pairs"]["early"]
    records = {}
    for k, ages in grid(pair):
        records[k] = {}
        for t in ages:
            p, n, r, f = map(int, k.ljust(4, "0"))
            fixed = {"00": p, "01": p, "10": p, "11": p + 2 * n - r + f}
            records[k][str(t)] = dict(fixed=fixed, D=1, corrected=dict(groups=35), aligned=0.8)
    records["0000"]["2208"]["aligned"] = 0.79
    records["001"][str(pair["end"])]["D"] = 0
    records["0011"]["2304"]["D"] = 0
    r = summarize(pair, records)
    assert [r["outcomes"][k]["transition"] for k in codes(4)[:4]] == ["lost", "retained", "gained", "absent"]
    assert r["effects"]["window"]["entry"]["mean"]["gain"] == 0
    assert r["effects"]["late"]["follow"]["mean"]["S"] == 1
    assert r["effects"]["window"]["review"]["direction"] == -1
    assert r["effects"]["window"]["new"]["mean"]["J"] == 2
    assert len(r["effects"]["window"]["review"]["raw"]) == 4
    assert len(r["effects"]["late"]["follow"]["raw"]) == 8
    both = {"early": r, "late": deepcopy(r)}
    assert decisions(both)["retained"] == ["entry", "new", "review"]
    both["late"]["effects"]["window"]["review"]["direction"] = 1
    assert decisions(both)["window"]["review"] == 0
    assert decisions(both)["retained"] == ["entry", "new"]
    with pytest.raises(ValueError):
        decisions({"late": r})


def test_reduced_swap_grid():
    rows = {
        b + k: dict(D=v)
        for b in "01"
        for k, v in zip(("0000", "1111", "0110", "1001", "0010", "1101"), (0, 1, 0.9, 0.1, 0.7, 0.3), strict=True)
    }
    assert reciprocal(rows)["joint"]["passed"] and reciprocal(rows)["recurrence"]["passed"]
    del rows["11101"]
    with pytest.raises(ValueError):
        reciprocal(rows)


def test_archived_replay_results():
    spec = plan()
    card = read(Path("reports/bi_liquid_v68j.json"))
    prior = read(PRIOR)["records"]
    assert card["plan_sha256"] == LOCK and card["panel"] == spec["panel"]
    assert set(card["control"]["fixed"].values()) == {card["control"]["D"]}
    for name, pair in spec["pairs"].items():
        result = card["pairs"][name]
        rows = result["records"]
        assert summarize(pair, rows) == result["stats"]
        for key, ages in grid(pair):
            assert tuple(map(int, rows[key])) == ages
            base = rows[key[0]][str(pair["start"])]["fixed"]["11"]
            for t, z in rows[key].items():
                assert set(z["fixed"]) == {"00", "01", "10", "11"}
                assert z["fixed"]["00"] == base
                if len(set(key)) == 1:
                    saved = prior[str(sources(pair)[int(key[0])])]["672"]["trace"][t]
                    check(z, saved)
                    if t == "2304":
                        check(z["reassigned"], saved["reassigned"])
        assert set(result["swaps"]) == set(codes(3))
        for k, r in result["swaps"].items():
            assert reciprocal(r["cells"]) == r["ratios"]
            identity(r["cells"], [rows[k[0]][str(pair["start"])], rows[k][str(pair["end"])]])
    assert decisions({k: r["stats"] for k, r in card["pairs"].items()}) == card["decisions"]
