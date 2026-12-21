"""Budget, causal initialization, optimization and standalone balanced BACA bundles."""

from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.balance_report import LIVE
from dev_slm_liquid.bundle_v49 import save_bundle
from dev_slm_liquid.efficiency import vocabulary_loss
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6 import BACA6
from dev_slm_liquid.v6_balanced import SIZES, Balanced6
from dev_slm_liquid.v6_balanced_train import check_active
from dev_slm_liquid.v6_report import summarize, validate_row
from dev_slm_liquid.v6_train import POSITIONS, UPDATES


def test_balanced_preserves_baseline_and_budget():
    small = BACA6.build(fixture(), "3M")
    original = small.metadata()
    rng = torch.random.get_rng_state()
    big = Balanced6.expand(small)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert small.metadata() == original
    assert big.neural.embedder.base is small.memory.embedder
    assert big.budget() == dict(trainable=3_537_952, entries=5_994_235)
    assert big.neural.core.base.step[0].out_features == 1280
    sizes = big.metadata()["stages"]
    sizes["core"] -= original["trainable"]
    increase = big.budget()["entries"] - original["entries"]
    assert sum(sizes.values()) == increase
    assert all(0.24 < v / increase < 0.27 for v in sizes.values())
    ids = torch.arange(32).view(2, 16) + 20
    for loops in (1, 4, 8):
        h, k = (s.neural.forward_hidden(ids, num_loops=loops)[0] for s in (small, big))
        torch.testing.assert_close(h, k, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(
            small.neural.embedder.project_logits(h), big.neural.embedder.project_logits(k), atol=2e-5, rtol=1e-5
        )
    with pytest.raises(ValueError, match="Inactive"):
        check_active(big.neural)
    with pytest.raises(ValueError, match="3M"):
        Balanced6.expand(big)
    big.memory.prelude.requires_grad_(True)
    with pytest.raises(ValueError, match="Unprotected"):
        big.budget()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_balanced_all_stages_learn_and_stay_causal(device):
    system = Balanced6.build(fixture())
    frozen = _fingerprint(system.memory)
    model = system.neural.to(device)
    ids = torch.arange(20, 52, device=device).view(2, 16)
    opt = torch.optim.AdamW(model.adapted().parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            h = model.forward_hidden(ids[:, :-1], num_loops=4)[0]
            loss = vocabulary_loss(model, h, ids[:, 1:], 0)
        loss.backward()
        opt.step()
    check_active(model)
    for p in model.adapted().parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in system.memory.parameters())
    model.cpu()
    assert frozen == _fingerprint(system.memory)
    x = ids.cpu()
    prefix = model.forward_hidden(x, num_loops=4)[0][:, :8]
    x[:, 8:] += 100
    torch.testing.assert_close(prefix, model.forward_hidden(x, num_loops=4)[0][:, :8])


def test_balanced_standalone_snapshot(tmp_path):
    system = Balanced6.build(fixture())
    parent = tmp_path / "parent.pt"
    path = tmp_path / "balanced.pt"
    save_bundle(system.memory, parent, arm="v49", parent=_fingerprint(system.memory))
    with torch.no_grad():
        system.neural.output_block.wo.weight.fill_(0.01)
    system.export(path, parent)
    with pytest.raises(FileExistsError):
        system.export(path, parent)
    parent.unlink()
    reloaded = Balanced6.load(path)
    assert reloaded.metadata() == system.metadata()
    ids = torch.arange(16, 28)[None]
    assert torch.equal(reloaded.generate(ids, 2), system.generate(ids, 2))
    payload = torch.load(path, weights_only=True)
    payload["adapted"]["vocabulary.table.weight"][0, 0] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="snapshot"):
        Balanced6.load(path)


def test_report_tracks_matched_v6_continuations():
    reports = Path(__file__).resolve().parents[1] / "reports"
    old = read(reports / "bi_liquid_v6.json")
    card = read(reports / "bi_liquid_v6_balanced.json")
    assert card["positions"] == POSITIONS and card["updates"] == UPDATES
    assert card["story_pool"] == old["story_pool"] and card["held"] == old["held"]
    assert list(card["seeds"]) == ["1701", "1702", "1703"]
    for seed, data in card["seeds"].items():
        prior = old["seeds"][seed]
        row = data["arms"]["mixed"]
        validate_row(row)
        assert row["source"] == prior["arms"]["3M.mixed"]["start"]
        assert row["parent"] == prior["parent"] and row["seed"] == int(seed)
        assert row["stream"] == prior["arms"]["3M.mixed"]["stream"] == prior["arms"]["5M.mixed"]["stream"]
        assert row["positions"] == POSITIONS and row["held"] == card["held"]
        assert row["stages"] == SIZES and row["entries"] == 5_994_235
        assert row["before"] == row["after"] == LIVE
        assert row["start"] != row["fingerprint"]
    assert card["results"]["mixed"] == summarize(card["seeds"].values(), "mixed")
