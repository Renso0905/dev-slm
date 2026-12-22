"""Verify complete paired archives and recompute the frozen decision on CPU."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69b_eval import decisions
from dev_slm_liquid.v69b_train import LOCK, design, validate


def test_replay_archive():
    s = design()
    meta = read(Path("reports/bi_liquid_v69b_replay.json"))
    assert meta["plan_sha256"] == LOCK
    assert set(meta["records"]) == {str(p["seed"]) for p in s["pairs"]}
    for p in s["pairs"]:
        validate(p, meta["records"][str(p["seed"])], s)
    assert sum(len(n["hashes"]) for pair in meta["records"].values() for n in pair.values()) == 576


def test_held_results():
    s = design()
    d = read(Path("reports/bi_liquid_v69b.json"))
    assert d["plan_sha256"] == LOCK
    assert d["panel"] == s["panel"]
    assert d["reference"] == read(Path("reports/bi_liquid_v69.json"))["reference"]
    assert decisions(d["records"], s) == d["decisions"]
