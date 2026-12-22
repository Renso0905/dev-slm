"""Reproduce the prospective v6.9 decisions from local scorecards."""

from copy import deepcopy
from pathlib import Path

import pytest

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69_rules import decisions
from dev_slm_liquid.v69_train import LOCK, design, validate


def test_replay_and_fork_integrity():
    spec = design()
    replay = read(Path("reports/bi_liquid_v69_replay.json"))
    assert replay["plan_sha256"] == LOCK
    assert set(replay["records"]) == {str(p["seed"]) for p in spec["pairs"]}
    for pair in spec["pairs"]:
        nodes = replay["records"][str(pair["seed"])]
        validate(pair, nodes)
        assert sum(len(v["hashes"]) for v in nodes.values()) == 41
        changed = deepcopy(nodes)
        changed["fade"]["parent"]["moments"] = "other"
        with pytest.raises(ValueError, match="Fork drift"):
            validate(pair, changed)
        changed = deepcopy(nodes)
        changed["control"]["batches"] = "other"
        with pytest.raises(ValueError, match="Budget"):
            validate(pair, changed)


def test_archived_readiness():
    spec = design()
    data = read(Path("reports/bi_liquid_v69.json"))
    assert data["plan_sha256"] == LOCK
    assert data["panel"] == spec["panel"]
    assert data["reference"] == read(Path("reports/bi_liquid_v68j.json"))["control"]
    assert data["decisions"] == decisions(data["records"], spec)
