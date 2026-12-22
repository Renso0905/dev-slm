"""CPU reconstruction of the decision from the v6.9D archive."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69d_rules import LOCK, archive, decisions, design


def test_frozen_checkpoints_and_assignments():
    s = design()
    c = read(Path("reports/bi_liquid_v69c_replay.json"))
    assert len(s["models"]) == 12
    assert s["reader"] == 1703 and s["schedule"] == "early" and s["training_targets"] == 0
    assert len(set(s["panel"]["prompts"].values())) == 4
    for seed, ages in s["models"].items():
        ref = c["records"][seed]["1703"]["early"]["hashes"]
        assert ages == {age: ref[age] for age in ("2208", "2304")}


def test_recovery_from_archived_group_ids():
    s = design()
    d = read(Path("reports/bi_liquid_v69d.json"))
    assert d["plan_sha256"] == LOCK and d["panel"] == s["panel"]
    assert decisions(d["records"], s, archive(s)) == d["decisions"]
