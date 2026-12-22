"""Recompute frozen v6.8K decisions and all replay checks from the compact scorecards."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68k_eval import check_records
from dev_slm_liquid.v68k_rules import decisions, summarize
from dev_slm_liquid.v68k_train import LOCK, design, locked, validate


def test_replay_card():
    _, old, prior = design()
    meta = read(Path("reports/bi_liquid_v68k_replay.json"))
    assert meta["plan_sha256"] == LOCK
    assert meta["origin"] == prior["origin"]
    assert meta["trees"].keys() == old["pairs"].keys()
    for name, nodes in meta["trees"].items():
        validate(nodes, prior["trees"][name])
    assert sum(len(r["hashes"]) for nodes in meta["trees"].values() for r in nodes.values()) == 284


def test_scorecard():
    spec, old, _ = design()
    prior = locked(Path("reports/bi_liquid_v68j.json"), spec["v68j"]["scores"])
    result = read(Path("reports/bi_liquid_v68k.json"))
    assert result["plan_sha256"] == LOCK
    assert result["control"] == prior["control"]
    assert result["panel"] == old["panel"]
    assert result["records"].keys() == old["pairs"].keys()
    stats = {}
    for name, pair in old["pairs"].items():
        records = result["records"][name]
        check_records(pair, records, prior["pairs"][name]["records"])
        stats[name] = summarize(records, pair, spec)
    assert stats == result["stats"]
    assert decisions(stats) == result["decisions"]
