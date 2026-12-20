"""The v6 width treatment, matched data and protected dual-path snapshot."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_liquid_balance import Words
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.bundle_v49 import save_bundle
from dev_slm_liquid.context_play import BATCH, STEPS, WIDTH
from dev_slm_liquid.reasoning_panels import evidence
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6 import BACA6, widen
from dev_slm_liquid.v6_eval import free_text
from dev_slm_liquid.v6_probe import NEW, battery_rows
from dev_slm_liquid.v6_report import NAMES, check_seed, comparison, summarize
from dev_slm_liquid.v6_train import POSITIONS, mix


def test_preserve_start_and_train_only_core():
    bank = fixture()
    frozen = _fingerprint(bank)
    small = BACA6.build(bank, "3M")
    rng = torch.random.get_rng_state()
    big = BACA6.build(bank, "5M")
    assert torch.equal(rng, torch.random.get_rng_state())
    assert small.budget() == {"trainable": 426784, "entries": 2883067}
    assert big.budget() == {"trainable": 2543072, "entries": 4999355}
    assert big.neural.prelude is bank.prelude
    ids = torch.arange(32).view(2, 16) + 20
    for depth in (1, 4, 8):
        h = big.neural.forward_hidden(ids, num_loops=depth)[0]
        torch.testing.assert_close(h, small.neural.forward_hidden(ids, num_loops=depth)[0], atol=2e-5, rtol=1e-5)
    step = big.neural.core.base.step
    assert not step[2].weight[:, 256:].count_nonzero()
    opt = torch.optim.SGD(big.neural.core.parameters(), lr=0.01)
    h[:, :, 0].sum().backward()
    assert step[2].weight.grad[:, 256:].abs().sum() > 0
    assert step[0].weight.grad[256:].count_nonzero() == 0
    opt.step()
    opt.zero_grad()
    big.neural.forward_hidden(ids, num_loops=4)[0][:, :, 0].sum().backward()
    assert step[0].weight.grad[256:].abs().sum() > 0
    assert all(p.grad is None for p in bank.parameters()) and frozen == _fingerprint(bank)
    with pytest.raises(ValueError):
        widen(big.neural.core, bank.seed)


def test_standalone_bundle_checks_metadata_and_core(tmp_path):
    system = BACA6.build(fixture(), "5M")
    p, q = tmp_path / "parent.pt", tmp_path / "bundle.pt"
    save_bundle(system.memory, p, arm="v49", parent=_fingerprint(system.memory))
    system.export(q, p)
    with pytest.raises(FileExistsError):
        system.export(q, p)
    p.unlink()
    assert BACA6.load(q).metadata() == system.metadata()
    payload = torch.load(q, weights_only=True)
    payload["meta"]["passes"] = 8
    torch.save(payload, q)
    with pytest.raises(ValueError):
        BACA6.load(q)
    payload["meta"]["passes"] = 4
    payload["core"]["base.step.2.weight"][0, -1] += 1
    torch.save(payload, q)
    with pytest.raises(ValueError):
        BACA6.load(q)


def test_exact_stream_match_by_source():
    x = torch.arange(STEPS * BATCH * WIDTH).reshape(STEPS, BATCH, WIDTH)
    rows = mix(x, -x)
    assert rows.shape == (1536, 32, 60) and POSITIONS == 2899968
    assert torch.equal(rows[:, :16].flatten(), x.flatten())
    assert torch.equal(rows[:, 16:].flatten(), -x.flatten())
    with pytest.raises(ValueError):
        mix(x, x[:-1])


def test_unique_permutations_without_answers_or_forced_decoding():
    tok = Words()
    panels = battery_rows(tok)
    assert len({row.prompt for panel in panels.values() for row in panel}) == 23 * 96
    for group in zip(*(panels[k] for k in NEW), strict=True):
        assert len({r.answer for r in group}) == 1
        for r in group:
            assert r.answer not in r.prompt.split()
    x = evidence(111500, "base")
    y = replace(x, answer="wrong")
    model = BACA6.build(fixture(), "3M")
    a, b = free_text(model, tok, [x, y], 3)
    assert a == b and len(a) == 3 and "wrong" not in tok.mapping


@pytest.mark.gpu
def test_bf16_width_update_preserves_reader():
    system = BACA6.build(fixture(), "5M")
    original = system.metadata()
    model = system.neural.cuda()
    opt = torch.optim.AdamW(model.core.parameters(), lr=0.001, fused=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.forward_hidden(torch.arange(20, 79, device="cuda")[None], num_loops=4)[0]
        loss = model.embedder.project_logits(h).float()[..., 0].mean()
    loss.backward()
    opt.step()
    model.cpu()
    current = system.metadata()
    assert current["fingerprint"] != original["fingerprint"] and current["parent"] == original["parent"]
    assert model.core.base.step[2].weight[:, 256:].abs().sum() > 0


def test_report_recomputes_all_arms_and_detects_unmatched_data():
    archive = read(Path(__file__).resolve().parents[1] / "reports/bi_liquid_v6.json")
    seeds = archive["seeds"]
    assert list(seeds) == ["1701", "1702", "1703"]
    assert archive["updates"] == 1536 and archive["positions"] == POSITIONS
    assert len(set(archive["held"].values())) == 3
    for seed in seeds.values():
        check_seed(seed)
        assert set(seed["zero_added"]["groups"]) <= set(range(12))
    assert archive["results"] == {k: summarize(seeds.values(), k) for k in ("prior", *NAMES)}
    assert archive["paired"] == {k: comparison(seeds.values(), k) for k in ("mixed", "shuffled")}
    seed = seeds["1703"]
    seed["arms"]["5M.mixed"]["stream"] = "tampered"
    with pytest.raises(ValueError, match="Different training data"):
        check_seed(seed)
