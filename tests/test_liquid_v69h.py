"""Paired layout, independent minima, identity and cohort checks for v6.9H."""

from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v69d_eval import packed
from dev_slm_liquid.v69g_panels import generate
from dev_slm_liquid.v69h_eval import masks
from dev_slm_liquid.v69h_panels import CELLS, audit, shuffled
from dev_slm_liquid.v69h_rules import decisions, design, summary, votes


def test_matched_orders_and_equal_mass():
    spec = design()
    base, _, _ = generate(
        torch.arange(12).view(4, 3).tolist(), 12, list(range(20, 120)), spec["seed"], spec["draw_seed"]
    )
    data, perms, _ = shuffled(base, spec["orders"], set())
    audit(data, base, perms, set())
    for group in data.values():
        for name, x in group.items():
            raw, final = masks(x[:8], name == "222")
            assert set(raw) == set(final) == {"rows", "starts"}
            assert torch.equal(final["starts"] > 0, final["rows"] > 0)
            for i in range(3):
                shares = ((x[:8, 0:60:5] % 3 == i) * final["starts"][:, 3:60:5]).sum(1)
                torch.testing.assert_close(shares, torch.full_like(shares, 1 / 3))
    perms["order1"][0] = perms["order1"][0].roll(1)
    with pytest.raises(ValueError, match="Unpaired"):
        audit(data, base, perms, set())


def solved(n):
    return packed(torch.arange(2400) < n * 8)


def example():
    return {
        c: dict(
            rows=solved(r),
            starts=solved(t),
            fixed_rows=solved(r),
            fixed_starts=solved(t if c != "222" else r),
            native=solved(0),
        )
        for c, r, t in zip(CELLS, [70, 70, 65, 60], [68, 65, 65, 80], strict=True)
    }


def test_minimum_can_move_and_overall_is_insufficient():
    s = design()
    orders = {k: example() for k in s["orders"]}
    row = summary(orders, "")
    assert row["rows"]["worst"]["order1"] == ["114"]
    assert row["starts"]["worst"]["order1"] == ["411", "141"]
    assert row["gain"] == 5 and row["balanced"] == -2
    assert votes(row, s["gates"])["reliable"] and votes(row, s["gates"])["rows_third"]
    orders["order4"]["114"]["rows"] = solved(61)
    updated = summary(orders, "")
    assert updated["gain"] == 5 and updated["least_gain"] == 4
    assert not votes(updated, s["gates"])["reliable"]
    assert not votes(dict(row, balanced=-3), s["gates"])["reliable"]


def test_joint_cohort_and_missing_layout():
    s = design()
    trace = {str(age): {o: example() for o in s["orders"]} for age in s["ages"]}
    records = {k: deepcopy(trace) for k in s["models"]}
    for i, key in enumerate(list(records)[:4]):
        records[key]["2304"]["order5"]["411"]["starts" if i % 2 else "fixed_starts"] = solved(64)
        result = decisions(records, s)
        assert result["passed"]["reliable"] == (i < 3)
    assert all(len(result["passes"][v]["reliable"]) == 10 for v in ("automatic", "final"))
    records[key]["2208"].pop("order1")
    with pytest.raises(ValueError, match="Missing order"):
        decisions(records, s)
