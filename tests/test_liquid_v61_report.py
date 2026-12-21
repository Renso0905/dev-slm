"""Reject mixed or misaligned v6.1 evidence even if headline totals look plausible."""

from copy import deepcopy

import pytest

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_balanced_train import REFERENCE
from dev_slm_liquid.v61_eval import BALANCED, ORDERS
from dev_slm_liquid.v61_report import aggregate, check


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
