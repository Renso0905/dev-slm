"""Cohort completeness and out-of-sample questions for v6.9I."""

import pytest

from dev_slm_liquid.v69h_rules import design as previous
from dev_slm_liquid.v69i_eval import cohort
from dev_slm_liquid.v69i_train import LOCK, design


def test_replication_keeps_protocol_and_replaces_cohort():
    spec = design()
    h = previous()
    assert spec["gates"] == h["gates"] and spec["ages"] == h["ages"]
    assert set(h["models"]).isdisjoint(str(p["seed"]) for p in spec["pairs"])
    assert set(h["orders"].values()).isdisjoint(spec["orders"].values())
    assert spec["panel"]["labels"] == h["panel"]["labels"]
    old = {v for group in h["panel"]["prompts"].values() for v in group.values()}
    new = {v for group in spec["panel"]["prompts"].values() for v in group.values()}
    assert len(new) == 20 and new.isdisjoint(old)
    with pytest.raises(ValueError, match="Missing trajectory"):
        cohort(spec, dict(plan_sha256=LOCK, records={}))
    with pytest.raises(ValueError, match="Training plan mismatch"):
        cohort(spec, dict(plan_sha256="older"))
