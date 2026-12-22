"""Compare automatic masks with serial visible history and test exact group recovery."""

from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v69_train import blend
from dev_slm_liquid.v69d_eval import causal_reads, packed
from dev_slm_liquid.v69d_panels import assign
from dev_slm_liquid.v69d_rules import bits, decisions, design, recovery

SPEC = design()


def test_token_lookup_causal_and_serial():
    ids = torch.tensor([[1, 2, 7, 1, 2, 8, 1, 2, 9], [1, 1, 1, 1, 2, 1, 1, 2, 3]])
    writes = torch.arange(18.0).view(2, 9, 1) / 20
    native = torch.full_like(writes, -0.15)
    reads, _ = causal_reads(ids, writes, native)
    for i in range(ids.size(1)):
        sl = slice(None, i + 1)
        short, _ = causal_reads(ids[:, sl], writes[:, sl], native[:, sl])
        for name in reads:
            torch.testing.assert_close(short[name], reads[name][:, sl])
        for r, seq in enumerate(ids.tolist()):
            for name, n in (("single", 1), ("lookup", 2)):
                js = [j for j in range(n, i + 1) if seq[j - n : j] == seq[i + 1 - n : i + 1]]
                expected = (writes[r, js].mean() * (i + 1) ** 0.5).tanh() if js else native[r, i, 0]
                torch.testing.assert_close(reads[name][r, i, 0], expected)
    assert torch.equal(reads["blend"], blend(ids, writes, native, 0.75))


def test_visible_final_locations_have_no_outcome_dependency():
    ids = torch.tensor([[3, 4, 5, 8, 0, 6, 4, 5, 7, 0, 2, 4, 5]])
    writes = torch.zeros(1, 13, 1)
    _, mask = causal_reads(ids, writes, writes)
    assert mask[0].nonzero().flatten().tolist() == [3, 8]
    ids[:, [3, 8]] = 9
    assert torch.equal(mask, causal_reads(ids, writes, writes)[1])


def test_reassignment_changes_only_cues():
    x = torch.tensor([0, 1, 2, 3, 4, 5, 6] * 9).repeat(2400, 1)
    pool = torch.arange(100, 200)
    ids = assign(x, torch.arange(4), pool, 12)
    assert torch.equal(ids != x, x < 4)
    assert torch.equal(ids, assign(x, torch.arange(4), pool, 12))
    assert len(ids[:, :4].unique()) == 100
    with pytest.raises(ValueError):
        assign(x, torch.arange(4), pool[:-1], 12)


def test_packed_and_frozen_cutoffs():
    hit = torch.zeros(2400, dtype=torch.bool)
    hit[:8] = True
    hit[-8:] = True
    hit[8:15] = True
    row = packed(hit)
    assert bits(row) == 1 + (1 << 299)
    with pytest.raises(ValueError):
        bits(dict(row, groups=3))
    rule = SPEC["thresholds"]

    def result(n, lookup, c):
        return recovery((1 << n) - 1, (1 << lookup) - 1, (1 << c) - 1, rule)

    assert result(28, 35, 38)["passed"]
    assert not result(28, 35, 37)["passed"]
    assert not result(27, 34, 37)["passed"]
    assert result(30, 60, 40)["net"] == 3
    assert not recovery(0, ((1 << 50) - 1) << 50, (1 << 50) - 1, rule)["passed"]
    assert result(35, 51, 35)["net"] is None


def test_joint_threshold_and_complete_panel():
    def model(n):
        return packed(torch.arange(2400) < 8 * n)

    row = {k: model(0 if k in ("reversed", "native") else 40) for k in SPEC["methods"]}
    data = {
        k: {p: {str(t): deepcopy(row) for t in SPEC["ages"]} for p in SPEC["panel"]["prompts"]} for k in SPEC["models"]
    }
    ref = {
        k: {
            "early": {
                str(t): {m: {f: v for f, v in z.items() if f != "mask"} for m, z in row.items()} for t in SPEC["ages"]
            }
        }
        for k in data
    }
    for i, key in enumerate(list(data)[:4]):
        data[key][list(SPEC["seeds"])[i % 3]]["2208"]["lookup"] = model(32)
        d = decisions(data, SPEC, ref)
        assert d["held"] and d["transfer"] == (i < 3)
    data[key]["held"]["2304"]["corrected"] = model(41)
    with pytest.raises(ValueError, match="control"):
        decisions(data, SPEC, ref)
    data.pop(key)
    with pytest.raises(ValueError, match="Incomplete"):
        decisions(data, SPEC, ref)
