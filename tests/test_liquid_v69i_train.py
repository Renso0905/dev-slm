"""No old inputs, substitutions, unequal budgets or schedule changes in v6.9I."""

from copy import deepcopy

import pytest

from dev_slm_liquid.v69b_train import schedule
from dev_slm_liquid.v69i_inputs import validate_inputs
from dev_slm_liquid.v69i_train import design, validate


def test_replication_manifest():
    s = design()
    assert s["default"] == "Balanced 6M" and s["training_targets"] == 12 * 2304 * 32 * 59
    assert [p["seed"] for p in s["pairs"]] == list(range(698101, 698113))
    assert [p["stream"] for p in s["pairs"]] == list(range(698301, 698313))
    assert len({v for d in s["panel"]["prompts"].values() for v in d.values()}) == 20
    w = schedule(s["intervention"]["start_after"]["early"])
    assert w[:1536] == [0.75] * 1536 and w[1919:] == [0.0] * 385 and w[1536] < 0.75
    for k in ("batches", "stream", "seed", "matcher", "start"):
        bad = deepcopy(s)
        bad["pairs"][0][k] = bad["pairs"][1][k]
        with pytest.raises(ValueError):
            validate_inputs(bad)


def test_complete_training_and_budget():
    s = design()
    records = {}
    for p in s["pairs"]:
        k = str(p["seed"])
        hashes = {str(t): f"{k}-{t}" for t in range(96, 2305, 96)}
        records[k] = dict(
            initial=p["start"],
            matcher=p["matcher"],
            batches=p["batches"],
            targets=4349952,
            start_after=0,
            schedule=s["schedule_hash"],
            hashes=hashes,
            losses=dict.fromkeys(hashes, 1.2),
            child={"model": hashes["2304"]},
            rng=dict(cpu=k, cuda=k),
        )
    validate(s, records)
    for field, v in (("targets", 4349951), ("start_after", 672), ("matcher", "old"), ("schedule", "different")):
        bad = deepcopy(records)
        bad[k][field] = v
        with pytest.raises(ValueError):
            validate(s, bad)
    del records[k]
    with pytest.raises(ValueError, match="Missing trajectory"):
        validate(s, records)
