"""Guard the archived comparisons, frozen probes, and input-only half gain."""

import math
from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_audit import HISTORY, cosine, half, verify
from dev_slm_liquid.v63_controls import compare
from dev_slm_liquid.v63_trace import distribution, entropy, masses, outcome_mask, probe_grads


def test_distinct_cosines_within_histories():
    x = torch.tensor([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0]])
    assert cosine(torch.stack([x, -x])) == pytest.approx(1 / 3, abs=1e-6)
    assert cosine(torch.eye(4)) == 0
    assert cosine(torch.ones(3, 4)) == 1


def test_shifted_attention_and_partition():
    p = distribution(torch.zeros(2, 63, 32))
    torch.testing.assert_close(entropy(p), torch.full((2,), math.log(63)))
    mask = torch.arange(12)[None, :].expand(2, -1) % 4 == 0
    parts = masses(p, mask)
    for key, n in (("match", 3), ("other_outcomes", 9), ("elsewhere", 51)):
        torch.testing.assert_close(parts[key], torch.full((2,), n / 63))
    raw = torch.zeros(1, 63, 32)
    raw[0, [2, 62], 0] = 1
    assert distribution(raw).argmax().item() == 3


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (2, 1, 0)])
def test_surface_masks(order):
    moves = torch.tensor([[1, 2, 3], [1, 2, 4], [1, 5, 3], [1, 5, 4]] * 3)
    rows = torch.cat([moves[:, order], torch.zeros(12, 2, dtype=torch.long)], 1)
    question = torch.tensor([[7, 2, 3]])[:, order]
    ids = torch.cat([rows.flatten(), question.flatten()])[None, :]
    assert outcome_mask(ids).tolist() == [[True, False, False, False] * 3]


def test_gradient_comparison_trims_extra_units_and_rejects_hidden_drift():
    h = torch.zeros(1)
    wide = (h, dict(a=torch.ones(4, 2), b=torch.ones(3, 5)))
    tiny = (h, dict(a=torch.ones(3, 2), b=torch.ones(3, 4)))
    assert compare(wide, tiny) == {}
    tiny[1]["b"][0, 1] = 0
    assert compare(wide, tiny) == dict(b=1.0)
    with pytest.raises(ValueError, match="drift"):
        compare(wide, (h + 1, tiny[1]))


@torch.no_grad()
def test_half_input_only_and_probe_is_read_only():
    system = Context6.build(fixture(), "depth")
    model = system.neural
    for block in (model.input_block, model.output_block):
        block.wo.weight.normal_(std=0.01)
    before = _fingerprint(model)
    ids = torch.arange(20, 44).view(2, 12)
    x = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    y = model.input_block(x, model.rope, is_causal=True)[0]
    h = model.core(x + 0.5 * (y - x), 2)
    z = model.coda(h, model.rope, is_causal=True)[0]
    expected = model.final_norm(model.output_block(z, model.rope, is_causal=True)[0])
    actual = half(system).forward_hidden(ids, num_loops=2)[0]
    torch.testing.assert_close(actual, expected)
    with torch.enable_grad():
        stats = probe_grads(model, ids, dict(match=model.core.match.weight, write=model.core.base.write.weight))
    assert all(v > 0 for v in stats.values())
    assert all(p.grad is None for p in model.parameters()) and before == _fingerprint(model)


def test_scorecards_match_archived_panels_and_parents():
    history = read(HISTORY)
    audit = read(Path("reports/bi_liquid_v63_audit.json"))
    trace = read(Path("reports/bi_liquid_v63_trace.json"))
    checks = read(Path("reports/bi_liquid_v63_controls.json"))["seeds"]
    assert trace.keys() == checks.keys() == audit["seeds"].keys() == history["seeds"].keys()
    for seed, row in audit["seeds"].items():
        ref = history["seeds"][seed]
        scores = row["scores"]
        for name in ("6M", "control", "depth"):
            verify(scores[name + "_4"], ref[name])
        verify(scores["6M_half_4"], ref["post_half"])
        for arm in ("control", "depth"):
            assert scores[arm + "_2"] == history["posthoc_depth"][seed][arm]["2"]
        assert row["target_counts"]["games"][-4:] == [0] * 4
        assert min(row["target_counts"]["stories"][-4:]) > 0
        assert trace[seed]["balanced"]["match"] == pytest.approx(ref["prior"]["mass"]["1"], abs=1e-6)
        assert not checks[seed]["gradient_delta"]["wrapper"]
        for name, panels in checks[seed]["wheels"].items():
            assert sum(p["strict"] for p in panels.values()) == scores[name + "_4"]["wheels"]
        assert scores.keys() == trace[seed]["transfer"].keys()
        for variant in scores.values():
            assert len(variant["followup"]["solved"]) == 8
            assert set(variant["exact"]) <= set(variant["solved"])
