"""Directional interaction, paired margins and the fixed lineage policy."""

import pytest

from dev_slm_liquid.v69c_rules import decisions, reversal
from dev_slm_liquid.v69c_train import design

SPEC = design()


def test_one_sign_per_block():
    def test(rows):
        return reversal({str(i): {"1701": a, "1702": 1, "1703": b} for i, (a, b) in enumerate(rows)}, SPEC["reversal"])

    tied = test([(1, 1)] * 12)
    assert tied["p"] == 1 and tied["ties"] == 12 and not tied["replicated"]
    four = test([(-1, 1)] * 4 + [(0, 0)] * 8)
    assert four["margins"] and four["full"] == 4 and four["p"] == 1 / 16 and not four["replicated"]
    one_sided = test([(0, 1)] * 12)
    assert one_sided["directional"] and not one_sided["replicated"]
    mixed = test([(-1, 1)] * 4 + [(-1, 0), (0, 1), (0, 1), (1, -1)] + [(0, 0)] * 4)
    assert mixed["p"] == 9 / 256 and mixed["opposite"] == 1 and mixed["replicated"]
    assert (mixed["net_early"], mixed["net_delayed"]) == (5, 4)


def records():
    def row(ok):
        return dict(aligned=0.8, D=int(ok), native=dict(groups=1), reversed=dict(groups=0), corrected=dict(groups=35))

    def trace(ok):
        rows = {str(age): row(ok) for age in SPEC["evaluation"]}
        rows["2304"]["reassigned"] = row(True)
        return rows

    return {
        r: {str(b["seed"]): dict(early=trace(r != "1701"), delayed=trace(r == "1701")) for b in SPEC["blocks"]}
        for r in SPEC["policy"]
    }


def test_independent_secondary_policy():
    x = records()
    d = decisions(x, SPEC)
    assert d["reversal"]["replicated"] and d["reversal"]["p"] == 1 / 4096
    assert d["policies"]["by_lineage"]["total"] == 36
    assert d["policies"]["early"]["total"] == 24 and not d["policies"]["early"]["reliable"]
    assert d["policies"]["by_lineage"]["versus_delayed"] == dict(better=12, tied=0, worse=0)
    for p in x["1702"].values():
        p["early"]["2208"]["D"] = 0
    d2 = decisions(x, SPEC)
    assert d["reversal"] == d2["reversal"] and not d2["policies"]["by_lineage"]["reliable"]
    assert d2["stats"]["1702"]["paired"]["neither"] == 12
    assert d2["stats"]["1702"]["early"]["acquired"] == 12 and d2["stats"]["1702"]["early"]["retained"] == 0


def test_no_missing_observations():
    x = records()
    x["1701"]["692101"]["early"].pop("2304")
    with pytest.raises(ValueError, match="Incomplete trace"):
        decisions(x, SPEC)
    x["1701"].pop("692101")
    with pytest.raises(ValueError, match="Incomplete pairs"):
        decisions(x, SPEC)
    x.pop("1701")
    with pytest.raises(ValueError, match="Missing lineage"):
        decisions(x, SPEC)
