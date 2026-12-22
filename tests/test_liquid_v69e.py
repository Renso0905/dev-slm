"""Frozen v6.9E panel, causal mask and decision tests."""

from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v65_panels import routes
from dev_slm_liquid.v69d_eval import causal_reads, packed
from dev_slm_liquid.v69e import compare, decisions, design
from dev_slm_liquid.v69e_panels import audit, generate


def test_matched_factorial():
    rings = torch.arange(12).reshape(4, 3)
    held = torch.arange(20, 120)
    data, y = generate(rings.tolist(), 12, held.tolist(), 694101)
    audit(data, y, rings, 12, held)
    for name, ids in data.items():
        x = ids[:24]
        writes = torch.randn(24, 63, 1)
        _, mask = causal_reads(x, writes, torch.zeros_like(writes))
        exact, _ = routes(x)
        assert torch.equal(mask[:, 3:60:5], exact.float())
        assert (mask.sum(1) == int(name[1])).all()
    bad = y.clone()
    bad[0] = bad[1]
    with pytest.raises(ValueError):
        audit(data, bad, rings, 12, held)


def cell(native=5, lookup=35, corrected=35):
    def pack(n):
        return packed(torch.arange(2400) < n * 8)

    return dict(native=pack(native), lookup=pack(lookup), corrected=pack(corrected), single=pack(0), reversed=pack(0))


def test_retention_and_recovery_are_independent():
    spec = design()
    assert compare(cell(), 50, spec)["both"]
    assert not compare(cell(), 51, spec)["use"]
    assert not compare(cell(), 34, spec)["use"]
    assert not compare(cell(native=26), 50, spec)["recovery"]
    assert not compare(cell(lookup=34), 50, spec)["recovery"]
    low = compare(cell(corrected=34), 35, spec)
    assert low["recovery"] and not low["use"]


def test_require_same_trajectories_and_paired_effects():
    spec = design()
    trace = {name: cell(lookup=45 if name[1] == "5" else 35) for name in spec["panel"]["prompts"]}
    records = {key: {str(t): deepcopy(trace) for t in spec["ages"]} for key in spec["models"]}
    for i, key in enumerate(list(records)[:4]):
        records[key]["2304"]["e5c0"]["lookup"] = cell(lookup=44)["lookup"]
        records[key]["2208"][list(trace)[i]] = cell(lookup=30)
        result = decisions(records, spec)
        assert result["robust"] == (i < 3)
        assert result["effects"]["evidence"]["lookup"]["up"] == 11 - i
        assert result["effects"]["competition"]["lookup"]["result"] == "unresolved"
    assert min(map(len, result["gates"]["both"]["cells"].values())) == 11
    records[key]["2208"].pop("e5c6")
    with pytest.raises(ValueError, match="Incomplete cell"):
        decisions(records, spec)
