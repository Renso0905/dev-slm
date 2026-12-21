"""Independent checks of frozen receiver interventions and archived contrasts."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v65 import encode, intervene
from dev_slm_liquid.v68_parts import hybrid
from dev_slm_liquid.v68_receiver import PRIOR, evaluate, receiver
from dev_slm_liquid.v68_transfer import shifted


def card(name):
    return read(Path(f"reports/bi_liquid_v68_{name}.json"))["records"]


@torch.inference_mode()
def test_patches_follow_the_chosen_position_and_layer():
    m = path(Context6.build(fixture(), "depth"), 5).eval()
    n = deepcopy(m)
    for t in n.core.parameters():
        t.add_(torch.randn_like(t) * 0.01)
    models = [m, n]
    ids, labels = questions()
    states = [encode(z, ids, False) for z in models]
    c = torch.linspace(-1, 1, len(ids))
    before = [_fingerprint(z) for z in models]
    for p, q, r, o in product(range(2), repeat=4):
        expected = deepcopy(models[o])
        expected.core.base.step = models[r].core.base.step
        expected.core.base.update = models[r].core.base.update
        logits = intervene(expected, states[p][0], states[q][1], c)
        actual = receiver(models, states, f"{p}{q}{r}{o}", c)[0]
        assert torch.equal(actual, logits)
    same = evaluate([m, m], ids, labels, ["0000", "1111"], by_pass=True)
    assert len(same["cells"]) == 20
    assert all(row == same["cells"]["0.0000"] for row in same["cells"].values())
    assert before == [_fingerprint(z) for z in models]


@torch.inference_mode()
def test_subdivision_and_transfer_leave_originals_unchanged():
    m = path(Context6.build(fixture(), "depth"), 5).eval()
    n = deepcopy(m)
    n.core.base.step[0].weight[:256].add_(torch.arange(256)[:, None] / 256)
    n.core.base.update.bias.add_(1)
    n.core.base.write.weight.add_(2)
    before = _fingerprint(m)
    partial = hybrid(m, n, "fc")
    actual = partial.core.base.step[0].weight
    assert torch.equal(actual[:, :384], m.core.base.step[0].weight[:, :384])
    assert torch.equal(actual[:, 384:], n.core.base.step[0].weight[:, 384:])
    full = shifted(m, m, n)
    rotated = shifted(m, m, n, rotate=True)
    assert torch.equal(full.core.base.write.weight, m.core.base.write.weight)
    torch.testing.assert_close(full.core.base.update.bias, n.core.base.update.bias)
    torch.testing.assert_close(full.core.base.step[0].weight, n.core.base.step[0].weight)
    change = (rotated.core.base.step[0].weight - m.core.base.step[0].weight)[:256]
    torch.testing.assert_close(change[:, 0], (torch.arange(256) / 256).roll(128))
    assert _fingerprint(m) == before


def test_all_factorial_cells_and_reciprocal_threshold():
    original = card("receiver")
    repeated = card("panel")
    assert set(original) == set(repeated) == {str(i) for i in range(6301, 6307)}
    for s, row in original.items():
        cells = row["cells"]
        assert len(cells) == (48 if s == "6302" else 32)
        for v in cells.values():
            assert v["D"] == pytest.approx((v["margin"] - v["reverse"]) / 2, abs=1e-6)
            assert v["groups"] == len(set(v["ids"]))
            assert v["groups"] * 4 <= v["pairs"] <= v["words"] / 2
        assert len(repeated[s]["cells"]) == len(repeated[s]["extra"]["cells"]) == 8
    for panel in (original, repeated):
        c = panel["6302"]["cells"]
        for bit in "01":
            early, rescue, damage, late = (c[f"{bit}.{k}"]["D"] for k in ("0000", "0010", "1101", "1111"))
            assert late > early
            assert min(rescue - early, late - damage) > 0.7 * (late - early)


def test_subdivision_and_cross_seed_controls():
    a, parts, transfer = card("receiver"), card("parts"), card("transfer")
    for bit in "01":
        for i, k in enumerate(("0010", "1101")):
            baseline = a["6302"]["cells"][f"{bit}.{k}"]
            v = parts[f"{bit}.{i}.all"]
            assert v["D"] == pytest.approx(baseline["D"], abs=1e-6)
            assert v["groups"] == baseline["groups"]
        for s in ("6301", "6302"):
            for key in ("0000", "0010"):
                tag = f"{bit}.{key}"
                assert transfer[s]["cells"][tag] == a[s]["cells"][tag]


def test_trace_matches_all_common_and_fine_controls():
    trace, original = card("trace"), card("receiver")
    old = read(PRIOR)
    assert set(trace) == set(original)
    for seed, series in trace.items():
        prior = old["records"][seed]["early"].copy()
        if seed == "6302":
            prior.update(old["fine"])
        assert set(series) == set(prior)
        for step, row in series.items():
            v = row["cells"]["1.1111"]
            assert v["aligned"] == prior[step]["aligned"]
            assert all(v[k] == n for k, n in prior[step]["corrected"].items())
        for tag, cell in series["1440"]["cells"].items():
            assert cell == original[seed]["cells"][tag]
