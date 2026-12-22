"""Frozen comparison grid, reciprocal swaps and exact attribution."""

from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v68h import FOCAL, PARTS, REFERENCE, comparisons, decompose, identity, recurrence


def test_grid_is_complete_and_matched():
    grid = list(comparisons())
    assert len(grid) == len({k for k, _, _ in grid}) == 39
    assert len({v for _, a, b in grid for v in (a, b)}) == 30
    assert Counter(k.split(".")[0] for k, _, _ in grid) == {"time": 12, "history": 18, "stream": 9}
    for name, a, b in grid:
        assert sum(x != y for x, y in zip(a, b, strict=True)) == 1
        if name.startswith("time."):
            assert (a[2], b[2]) in ((1824, 1920), (2112, 2208))
        elif name.startswith("stream."):
            assert (a[1], b[1]) == ("680704", "680702")
        else:
            assert int(a[0]) > int(b[0])
    assert {b for name, _, b in grid if name in FOCAL} == {
        ("960", "680702", 1920),
        ("672", "680702", 1920),
        ("672", "680704", 2208),
    }


def test_attribution_splits_only_the_interaction_equally():
    assert PARTS == ("read", "prefix", "question", "recurrence", "projection")
    cells = {}
    for bits in product(range(2), repeat=5):
        r, p, q, c, o = bits
        cells["".join(map(str, bits))] = dict(D=1 + r - 2 * p + 3 * q + 4 * c - 5 * o + 6 * r * c)
    result = decompose(cells)
    assert result == dict(
        delta=7, interaction=6, contributions=dict(read=4, prefix=-2, question=3, recurrence=7, projection=-5)
    )
    del cells["10101"]
    with pytest.raises(ValueError, match="Incomplete"):
        decompose(cells)


def test_recurrence_requires_both_directions_on_both_reads():
    cells = {
        r + k: dict(D=d) for r in "01" for k, d in zip(("0000", "0010", "1101", "1111"), (0, 7, 3, 10), strict=True)
    }
    assert recurrence(cells)["passed"]
    for bit in "01":
        for k, d in (("0010", 6.9999999), ("1101", 3.0000001), ("1111", 0), ("1111", -1)):
            result = recurrence({**cells, bit + k: dict(D=d)})
            assert not result["passed"]
            if d <= 0:
                assert result["reads"][int(bit)]["recovery"] is None
    assert recurrence({**cells, "10010": dict(D=13)})["reads"][1]["recovery"] == 1.3


def test_identity_checks_both_endpoints():
    cell = dict(groups=17, D=0.24, aligned=0.6)
    rows = {k: cell for k in ("00000", "11111")}
    refs = [dict(corrected=dict(groups=17), D=0.24, aligned=0.6)] * 2
    identity(rows, refs)
    for k in rows:
        for field in cell:
            with pytest.raises(ValueError, match="drift"):
                identity({**rows, k: {**cell, field: 0}}, refs)


def test_archived_swaps_reproduce_full_grid():
    ref = read(REFERENCE)
    report = read(Path("reports/bi_liquid_v68h.json"))
    assert report["source_plan"] == ref["plan_sha256"]
    assert report["prompts"] == ref["prompts"] and report["labels"] == ref["labels"]
    assert tuple(report["parts"]) == PARTS
    assert set(report["records"]) == {k for k, _, _ in comparisons()}
    endpoints = {}
    for name, a, b in comparisons():
        row = report["records"][name]
        assert tuple(row["a"]) == a and tuple(row["b"]) == b
        cells = row["cells"]
        refs = [ref["records"][h][s]["trace"][str(t)] for h, s, t in (a, b)]
        identity(cells, refs)
        for k, v in decompose(cells).items():
            assert row[k] == v
        for bit, source in zip("01", (a, b), strict=True):
            own = cells[bit * 5]
            assert endpoints.setdefault(source, own) == own
        for v in cells.values():
            assert 0 <= v["groups"] <= 300 and 0 <= v["aligned"] <= 1
        if name in FOCAL:
            assert row["recurrence"] == recurrence(cells)
        else:
            assert "recurrence" not in row
    assert len(endpoints) == 30


def test_680704_late_group_threshold_in_the_archived_factorial():
    report = read(Path("reports/bi_liquid_v68h.json"))
    for t in (2208, 2304):
        row = report["records"][f"history.960-672.680704.{t}"]
        for bits, score in row["cells"].items():
            assert (score["groups"] >= 35) == (bits[0] + bits[2] + bits[3] == "111")
