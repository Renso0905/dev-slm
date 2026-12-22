"""Reject mixed or misaligned v6.1 evidence even if headline totals look plausible."""

from copy import deepcopy
from pathlib import Path

import pytest

from dev_slm_liquid.balance_report import LIVE
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_balanced_train import REFERENCE
from dev_slm_liquid.v61 import ARMS
from dev_slm_liquid.v61_eval import BALANCED, ORDERS
from dev_slm_liquid.v61_report import NAMES, aggregate, check


def test_matched_controls_and_errors():
    v6 = read(REFERENCE)
    small = v6["seeds"]["1702"]["arms"]["3M.mixed"]
    big = read(BALANCED)["seeds"]["1702"]["arms"]["mixed"]
    row = dict(
        big, reserve=big["language"]["fresh"], gates={}, orders={k: [[]] * len(ORDERS) for k in ("solved", "exact")}
    )

    def validate(item):
        check(item, 1702, "balanced", small, big, v6["held"])

    validate(row)
    for key, bad in (
        ("seed", 1701),
        ("parent", "different"),
        ("stream", "wrong"),
        ("positions", big["positions"] + 1),
        ("loss_by_64", big["loss_by_64"][:-1]),
        ("entries", big["entries"] - 1),
        ("orders", dict(solved=[], exact=[])),
        ("before", dict(big["before"], stable_blank=1)),
        ("gates", {"pre": 0.5}),
    ):
        with pytest.raises(ValueError):
            validate({**row, key: bad})
    broken = deepcopy(row)
    broken["orders"]["exact"][0] = [2]
    with pytest.raises(ValueError, match="group"):
        validate(broken)
    result = aggregate([{"arms": {"3M": small, "6M": big, "balanced": row}}], "balanced")
    assert result["paired"]["6M"] == {"gained": [0], "lost": [0]}
    assert result["paired"]["3M"] == {"gained": [0], "lost": [7]}
    assert result["groups"]["new"] == [4]
    assert result["orders"]["solved"] == [0]


def test_v61_archived_pairs_and_totals():
    card = read(Path("reports/bi_liquid_v61.json"))
    assert list(card["seeds"]) == ["1701", "1702", "1703"]
    assert (card["positions"], card["updates"]) == (2_899_968, 1536)
    for seed, runs in card["seeds"].items():
        baseline = read(REFERENCE)["seeds"][seed]["arms"]["3M.mixed"]
        assert runs["3M"]["fingerprint"] == baseline["fingerprint"]
        assert runs["6M"]["fingerprint"] == read(BALANCED)["seeds"][seed]["arms"]["mixed"]["fingerprint"]
        for arm in ARMS:
            run = runs[arm]
            assert run["stream"] == baseline["stream"] and run["source"] == baseline["start"]
            assert run["before"] == run["after"] == LIVE
            assert len(run["loss_by_64"]) * 64 == card["updates"]
    for arm in NAMES:
        rows = [runs[arm] for runs in card["seeds"].values()]
        result = card["results"][arm]
        assert result["language"]["fresh"]["correct"] == sum(r["language"]["fresh"]["correct"] for r in rows)
        assert result["reserve"]["correct"] == sum(r["reserve"]["correct"] for r in rows)
        assert result["groups"]["new"] == [len(r["solved"]) for r in rows]
        assert result["strict"] == [len(r["exact"]) for r in rows]
        assert result["wheels"] == sum(sum(r["wheels"].values()) for r in rows)
        for metric in ("exact", "solved"):
            assert result["orders"][metric] == [sum(map(len, r["orders"][metric])) for r in rows]
