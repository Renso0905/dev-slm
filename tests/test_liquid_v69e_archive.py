"""Reconstruct every v6.9E decision from the archived 300-bit group masks."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69e import LOCK, decisions, design


def test_frozen_factorial_archive():
    spec = design()
    data = read(Path("reports/bi_liquid_v69e.json"))
    assert data["plan_sha256"] == LOCK and data["panel"] == spec["panel"]
    assert spec["training_targets"] == 0 and spec["default"] == "Balanced 6M"
    assert len(spec["models"]) == 12 and spec["ages"] == [2208, 2304]
    assert len(set(spec["panel"]["prompts"].values())) == 9
    assert decisions(data["records"], spec) == data["decisions"]
