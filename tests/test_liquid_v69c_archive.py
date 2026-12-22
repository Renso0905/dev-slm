"""Replay the input checks and frozen v6.9C decision from the compact cards."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69c_rules import decisions
from dev_slm_liquid.v69c_train import LOCK, design, validate


def test_training_archive():
    s = design()
    m = read(Path("reports/bi_liquid_v69c_replay.json"))
    assert m["plan_sha256"] == LOCK
    assert set(m["records"]) == {str(b["seed"]) for b in s["blocks"]}
    for b in s["blocks"]:
        nodes = m["records"][str(b["seed"])]
        validate(b, nodes, s)
        assert sum(len(info["hashes"]) for pair in nodes.values() for info in pair.values()) == 144


def test_blocked_scores():
    spec = design()
    data = read(Path("reports/bi_liquid_v69c.json"))
    assert data["plan_sha256"] == LOCK
    assert data["panel"] == spec["panel"]
    assert data["reference"] == read(Path("reports/bi_liquid_v69b.json"))["reference"]
    assert decisions(data["records"], spec) == data["decisions"]
