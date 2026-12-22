"""Synthetic positive, negative and boundary controls for the v6.8I screen."""

from pathlib import Path

import pytest

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68g_eval import outcome
from dev_slm_liquid.v68g_train import validate
from dev_slm_liquid.v68h import decompose, identity
from dev_slm_liquid.v68i_rules import ALL, LATE, contrast, decision, onset, signature
from dev_slm_liquid.v68i_train import LOCK, ROWS, STREAMS, design


def cells(bit):
    return {b: dict(groups=35 if b[0] + b[2] + b[3] == bit * 3 else 34, aligned=0.8, D=0.0000001) for b in ALL}


@pytest.mark.parametrize("bit", ["0", "1"])
def test_direction_and_all_three_component_omissions(bit):
    data = cells(bit)
    result = signature(data, bit)
    assert result["strict"] and result["necessary"] and result["sufficient"]
    assert result["transfer"] == ("10110" if bit == "1" else "01001")
    assert result["reverse"] == ("01001" if bit == "1" else "10110")
    for name, index in zip(("read", "question", "recurrence"), (0, 2, 3), strict=True):
        key = result["omit"][name]
        assert key[index] != bit and sum(k == bit for k in key) == 2
        altered = signature({**data, key: dict(groups=35, aligned=0, D=-1)}, bit)
        assert altered["sufficient"] and not altered["necessary"] and not altered["strict"]
        assert altered["extras"] == [key]
    for key, v in data.items():
        if v["groups"] == 35:
            for field, value in (("aligned", 0.799999), ("D", 0), ("groups", 34)):
                altered = signature({**data, key: {**v, field: value}}, bit)
                assert altered["failed"] == [key] and not altered["strict"] and altered["necessary"]
    del data["00000"]
    with pytest.raises(ValueError):
        signature(data, bit)


def test_informative_eligibility_uses_only_intact_models():
    strong = dict(presence=True, late=[35, 35])
    weak = dict(presence=False, late=[34, 34])
    for i, h in enumerate(ROWS):
        crosses = {t: dict(cells=cells(str(i))) for t in LATE}
        scores = dict.fromkeys(ROWS, weak)
        assert contrast(scores, crosses)["status"] == "neither passes"
        scores[h] = strong
        result = contrast(scores, crosses)
        assert result["donor"] == h and result["strict"]
        crosses["2304"]["cells"][result["ages"]["2304"]["transfer"]]["D"] = 0
        assert not contrast(scores, crosses)["strict"]
        scores[ROWS[1 - i]] = dict(presence=False, late=[35, 0])
        assert contrast(scores, crosses)["status"] == "intermediate counterpart"
        scores[ROWS[1 - i]] = strong
        assert contrast(scores, crosses)["status"] == "both pass"


def test_study_decision_rounds_up_and_requires_complete_streams():
    for n in range(9):
        for hits in range(n + 1):
            pairs = {
                str(s): dict(
                    status="informative" if i < n else "both pass", strict=i < hits, necessary=i < hits, sufficient=True
                )
                for i, s in enumerate(STREAMS)
            }
            result = decision(pairs)
            assert result["informative"] == n
            assert result["required"] == [None, None, None, 3, 3, 4, 5, 6, 6][n]
            assert result["verdict"] == (
                "inconclusive" if n < 3 else "supported" if hits / n >= 0.75 else "not replicated"
            )
    pairs.pop("680901")
    with pytest.raises(ValueError):
        decision(pairs)


def test_joint_and_recurrence_are_separate_reciprocal_tests():
    data = cells("1")
    for bit in "01":
        for k, v in (("0000", 0.2), ("1111", 0.3), ("0110", 0.29), ("1001", 0.21), ("0010", 0.27), ("1101", 0.23)):
            data[bit + k]["D"] = v
    r = onset(data)
    assert r["informative"] and r["joint"]["passed"] and r["recurrence"]["passed"]
    for bit in "01":
        for k, v in (("0110", 0.2899999), ("1001", 0.2100001)):
            r = onset({**data, bit + k: dict(D=v)})
            assert not r["joint"]["passed"] and r["recurrence"]["passed"]
        assert not onset({**data, bit + "1111": dict(D=0.2999999)})["informative"]


def test_prior_discovery_as_positive_control_only():
    ref = read(Path("reports/bi_liquid_v68h.json"))["records"]
    for t in LATE:
        row = ref[f"history.960-672.680704.{t}"]
        assert signature(row["cells"], "1")["strict"]
    for row in ref.values():
        if "recurrence" in row:
            r = onset(row["cells"])
            assert r["joint"]["passed"]
            assert r["recurrence"]["passed"] == row["recurrence"]["passed"]


def test_prospective_archive_matches_frozen_plan():
    plan = design()
    card = read(Path("reports/bi_liquid_v68i.json"))
    assert card["plan_sha256"] == LOCK and card["parts"] == plan["parts"]
    assert card["pairs"].keys() == plan["candidates"].keys() == card["records"].keys()
    assert all(card[k] == v for k, v in plan["frozen_panel_reference"].items())
    for s, pair in card["pairs"].items():
        records = card["records"][s]
        assert set(records) == set(ROWS)
        summary = {h: outcome(records[h]["trace"]) for h in ROWS}
        assert pair["status"] == contrast(summary, pair["primary"])
        for t in LATE:
            primary = pair["primary"][t]
            identity(primary["cells"], [records[h]["trace"][t] for h in ROWS])
        for h, r in records.items():
            validate(r, plan, h, int(s), plan["histories"][h]["fork"]["moments"])
            assert (h in pair["fork_swaps"]) == summary[h]["presence"]
            if h in pair["fork_swaps"]:
                swap = pair["fork_swaps"][h]
                fork = card["forks"][h]
                identity(swap["cells"], [fork, r["trace"]["2304"]])
                if fork["corrected"]["groups"] < 35:
                    assert swap["signature"] == signature(swap["cells"], "1")
            first = summary[h]["first_ge35"]
            assert (h in pair["windows"]) == (first is not None and first > 1632)
            if h in pair["windows"]:
                window = pair["windows"][h]
                assert window["end"] == first
                identity(window["cells"], [r["trace"][str(t)] for t in (first - 96, first)])
                assert window["ratios"] == onset(window["cells"])
        for block in ("primary", "fork_swaps", "windows"):
            for row in pair[block].values():
                assert all(row[k] == v for k, v in decompose(row["cells"]).items())
    assert card["stats"] == decision({s: row["status"] for s, row in card["pairs"].items()})
