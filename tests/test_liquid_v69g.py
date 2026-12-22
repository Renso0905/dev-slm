"""Check causal reads against serial history and freeze paired cohort gates."""

from collections import defaultdict
from copy import deepcopy

import pytest
import torch

from dev_slm_liquid.v69d_eval import causal_reads, packed
from dev_slm_liquid.v69g_eval import context, final_masks, weights
from dev_slm_liquid.v69g_panels import CELLS, FAMILIES, audit, generate
from dev_slm_liquid.v69g_rules import decisions, design, votes


def test_serial_causal_weighting():
    ids = torch.tensor([[1, 2, 5, 1, 2, 6, 5, 1, 2, 8, 9, 1, 2], [0, 1, 2, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3]])
    rank = torch.arange(ids.size(1)).expand_as(ids).flip(1)
    w = weights(ids, rank)
    writes = torch.arange(ids.numel()).reshape(*ids.shape, 1) / 20
    native = torch.full_like(writes, -0.2)
    scale = torch.arange(1, ids.size(1) + 1).view(1, -1, 1).sqrt()
    actual = {k: context(v, writes, native, scale) for k, v in w.items()}
    assert torch.equal(actual["rows"], causal_reads(ids, writes, native)[0]["lookup"])
    for i in range(ids.size(1)):
        short = weights(ids[:, : i + 1], rank[:, : i + 1])
        for k in w:
            assert torch.equal(short[k], w[k][:, : i + 1, : i + 1])
        for b, row in enumerate(ids.tolist()):
            groups = defaultdict(list)
            for j in range(2, i + 1):
                if row[j - 2 : j] == row[i - 1 : i + 1]:
                    groups[row[j - 3] if j > 2 else None].append(j)
            for method in ("starts", "sample"):
                vals = []
                for js in groups.values():
                    if method == "sample":
                        js = [min(js, key=lambda j: rank[b, j].item())]
                    vals.append(writes[b, js].mean())
                expected = (torch.stack(vals).mean() * scale[0, i, 0]).tanh() if vals else native[b, i, 0]
                torch.testing.assert_close(actual[method][b, i, 0], expected)


def test_assignments_and_visible_weights():
    rings = torch.arange(12).reshape(4, 3)
    pool = torch.arange(20, 120)
    s = design()
    data, y, ranks = generate(rings.tolist(), 12, pool.tolist(), s["seed"], s["draw_seed"])
    audit(data, y, ranks, rings, 12, pool)
    assert len(CELLS) == 13
    for name, ids in data.items():
        x, r = ids[:32], ranks[:32]
        final = final_masks(x, r, weights(x, r))
        assert torch.equal(final["rows"], final["starts"]) == (name == "222")
        for m in ("starts", "sample"):
            for symbol in range(3):
                subset = (x[:, 0:60:5] % 3) == symbol
                mass = (subset * final[m][:, 3:60:5]).sum(1)
                torch.testing.assert_close(mass, torch.full_like(mass, 1 / 3))
        assert torch.equal(final["starts"] > 0, final["rows"] > 0)
    with pytest.raises(ValueError):
        audit(data, y, torch.zeros_like(ranks), rings, 12, pool)


def test_exact_thresholds_and_permutation_sums():
    gates = design()["gates"]
    x = {k: dict(starts=5 * len(v), sample=7 * len(v)) for k, v in FAMILIES.items()}
    x["222"]["starts"] = -2
    assert votes(x, gates)["broader"] and votes(x, gates)["retained"]
    x["321"]["starts"] -= 1
    assert votes(x, gates)["starts"] and not votes(x, gates)["broader"]
    x["411"]["starts"] -= 1
    assert not votes(x, gates)["starts"] and not votes(x, gates)["retained"]


def test_no_substitution_across_views_or_ages():
    s = design()

    def solved(n):
        return packed(torch.arange(2400) < n * 8)

    panel = {c: {k: solved(60 if k.endswith("starts") and c != "222" else 55) for k in s["routes"]} for c in CELLS}
    records = {k: {str(age): deepcopy(panel) for age in s["ages"]} for k in s["models"]}
    for i, key in enumerate(list(records)[:4]):
        records[key]["2304"]["311"]["starts" if i % 2 else "fixed_starts"] = solved(59)
        result = decisions(records, s)
        assert result["passed"]["starts"] == (i < 3)
    assert all(len(result["passes"][v]["starts"]) == 10 for v in ("automatic", "final"))
    records[key]["2208"]["222"]["fixed_starts"] = solved(56)
    with pytest.raises(ValueError, match="Balanced"):
        decisions(records, s)
