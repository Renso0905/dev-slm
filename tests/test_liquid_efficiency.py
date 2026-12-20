"""Regression tests for the opt-in v4.9 training paths."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.layers import TiedFactorizedEmbedding
from dev_slm_liquid import study_efficiency as study
from dev_slm_liquid.binding import V418
from dev_slm_liquid.efficiency import ColumnUpdate, optimizer, vocabulary_loss
from dev_slm_liquid.external_efficiency import COUNT, START, pair
from dev_slm_liquid.model import scratch
from dev_slm_liquid.report_efficiency import LIMITS, check_probes, confirmation
from dev_slm_liquid.study_efficiency import ARMS, ROWS, WIDTH, train


def test_column_orientation_cautious_decay_and_empty_state():
    p = nn.Parameter(torch.tensor([[1.0, -1.0, 2.0], [1.0, 1.0, 1.0]]))
    untouched = nn.Parameter(torch.ones_like(p))
    opt = ColumnUpdate([p, untouched], lr=0.1, weight_decay=0.2)
    p.grad = torch.tensor([[3.0, 3.0, 0.0], [4.0, -4.0, 0.0]])
    direction = torch.tensor([[0.6, 0.6, 0.0], [0.8, -0.8, 0.0]])
    expected = torch.tensor([[0.98, -1.0, 2.0], [0.98, 1.0, 1.0]]) - 0.02 * 2**0.5 * direction
    opt.step()
    torch.testing.assert_close(p, expected)
    assert not opt.state and torch.equal(untouched, torch.ones_like(p))
    with pytest.raises(ValueError):
        ColumnUpdate([nn.Parameter(torch.ones(2))], 0.1, 0.0)


def test_hidden_only_and_schedule():
    model = scratch("BACA", seed=1701, gain=0.125, design=V418())
    opt = optimizer(model, 1e-4, columns=True)
    matrices = {id(p) for group in opt.muon.param_groups for p in group["params"]}
    rest = [id(p) for group in opt.adamw.param_groups for p in group["params"]]
    assert matrices == {id(p) for p in model.parameter_groups_for_optim()[0]}
    assert len(set(rest)) == len(rest) and not matrices.intersection(rest)
    assert matrices.union(rest) == {id(p) for p in model.parameters()}
    for module in (model.embedder, model.cell, model.pointer):
        assert all(id(p) in rest for p in module.parameters())
    opt.set_lr_multiplier(0.25)
    assert opt.muon.param_groups[0]["lr"] == opt.adamw.param_groups[0]["lr"] == 2.5e-5
    assert ROWS * WIDTH == 131072
    with pytest.raises(ValueError):
        train(model, torch.ones(8, 65), ARMS["column32"])


def check_loss(device):
    torch.manual_seed(15)
    model = nn.Module()
    model.embedder = TiedFactorizedEmbedding(32, 8, 16).to(device)
    rows = torch.randint(0, 32, (3, 8), device=device)
    calls = []
    for chunk in (0, 21, 8):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            h = model.embedder.embed(rows[:, :-1])
            h.retain_grad()
            loss = vocabulary_loss(model, h, rows[:, 1:], chunk)
        loss.backward()
        vector = torch.cat([p.grad.float().flatten() for p in [h, *model.parameters()]])
        calls.append((loss.detach(), vector))
    for value, grad in calls[1:]:
        torch.testing.assert_close(value, calls[0][0])
        if device == "cpu":
            torch.testing.assert_close(grad, calls[0][1], atol=1e-6, rtol=1e-5)
        else:
            assert (grad - calls[0][1]).norm() < 0.02 * calls[0][1].norm()


def test_tied_projection_uneven_slices():
    check_loss("cpu")


@pytest.mark.gpu
def test_tied_projection_bfloat16():
    check_loss("cuda")


def test_checkpoint_only_above_limit(monkeypatch):
    model = nn.Module()
    model.embedder = TiedFactorizedEmbedding(32, 8, 16)
    rows = torch.arange(12).view(3, 4)
    h = model.embedder.embed(rows)
    calls = []

    def sliced(*args, **kwargs):
        calls.append(kwargs)
        return torch.tensor(0.0), {}

    monkeypatch.setattr("dev_slm_liquid.efficiency.checkpointed_mtp_ce_loss", sliced)
    for size in (0, 12, 13, 11):
        vocabulary_loss(model, h, rows, size)
    assert calls == [{"chunk_tokens": 11, "use_checkpoint": True}]


def test_continuation_reloads_only_neural_weights(monkeypatch, tmp_path):
    def parent(root, seed):
        m = scratch("BACA", seed=seed, gain=0.125, design=V418())
        return m, _fingerprint(m)

    monkeypatch.setattr(study, "parent", parent)
    monkeypatch.setattr(study, "count", lambda model: sum(p.numel() for p in model.parameters()))
    model, initial = parent(None, 1701)
    monkeypatch.setattr(study, "ROWS", 32)
    data = torch.randint(16, 100, (32, WIDTH + 1))
    result = train(model, data, ARMS["reduced32"])
    assert result["steps"] == 1 and result["targets"] == 32 * WIDTH
    fp = _fingerprint(model)
    assert fp != initial and not model.training
    weights = dict(model.named_parameters())
    path = tmp_path / "reduced32.pt"
    torch.save(weights, path)
    record = dict(
        initial=initial,
        arm="reduced32",
        seed=1701,
        config=ARMS["reduced32"].config(),
        fingerprint=fp,
        entries=study.count(model),
    )
    (tmp_path / "reduced32.json").write_text(json.dumps(record))
    loaded = study.restore(None, tmp_path, 1701, "reduced32")
    assert _fingerprint(loaded) == fp
    torch.save({**weights, "fake.buffer": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="parameter set"):
        study.restore(None, tmp_path, 1701, "reduced32")


def test_development_score_is_bound_to_snapshot_and_limits():
    row = dict(fingerprint="current", correct=LIMITS.copy())
    assert check_probes(row, "current") == LIMITS
    with pytest.raises(ValueError):
        check_probes(row, "other")
    row["correct"]["multiword"] += 1
    with pytest.raises(ValueError):
        check_probes(row, "current")


@pytest.mark.parametrize("scope", ["outer", "ff"])
def test_selective_optimizer_partitions_and_round_trip(scope):
    model = scratch("BACA", seed=1701, gain=0.125, design=V418())
    opt = optimizer(model, 1e-4, columns=True, scope=scope)
    params = [p for part in (opt.columns, opt.muon, opt.adamw) for g in part.param_groups for p in g["params"]]
    assert len(params) == len({id(p) for p in params}) == len(list(model.parameters()))
    normalized = opt.columns.param_groups[0]["params"]
    expected = (
        model.prelude.muon_parameters() + model.coda.muon_parameters()
        if scope == "outer"
        else [
            getattr(block, name).weight
            for block in (model.prelude, model.core, model.coda)
            for name in ("w_gate", "w_up", "w_down")
        ]
    )
    assert {id(p) for p in normalized} == {id(p) for p in expected}
    opt.set_lr_multiplier(0.5)
    p = normalized[0]
    previous = p.detach().clone()
    p.grad = torch.ones_like(p)
    opt.step()
    assert not torch.equal(previous, p)
    opt.zero_grad()
    assert p.grad is None
    fresh = optimizer(model, 1e-4, columns=True, scope=scope)
    fresh.load_state_dict(opt.state_dict())
    assert fresh.columns.param_groups[0]["lr"] == 5e-5
    with pytest.raises(ValueError, match="scope"):
        fresh.load_state_dict({**opt.state_dict(), "scope": "wrong"})


def test_external_rebinding_fixes_prompt_and_record_multiset_of_words():
    for i in range(START, START + COUNT):
        left, right = pair(i)
        assert left.prompt == right.prompt and left.answer != right.answer
        assert left.scope == right.scope and left.scope.split == "development"
        assert sorted(" ".join(left.records).split()) == sorted(" ".join(right.records).split())


def test_scorecards_match_experiment_and_reject_confirmation_drift(tmp_path):
    root = Path(__file__).resolve().parents[1] / "reports"
    data = json.loads((root / "bi_liquid_efficiency.json").read_text())
    fingerprints = {(r["seed"], r["arm"]): r["fingerprint"] for r in data["runs"]}
    assert len(data["runs"]) == len(fingerprints) == len(study.SEEDS) * len(ARMS)
    assert data["configs"] == {key: arm.config() for key, arm in ARMS.items()}
    for row in data["runs"]:
        assert row["seed"] in study.SEEDS and row["arm"] in ARMS
        check_probes(row, fingerprints[row["seed"], row["arm"]])
    for row in json.loads((root / "bi_liquid_external.json").read_text())["runs"]:
        key = row["seed"], row["arm"]
        expected = data["parents"][str(key[0])] if key[1] == "v49" else fingerprints[key]
        assert row["fingerprint"] == expected
    for record in data["confirmation"]:
        dest = tmp_path / f"confirm_{record['seed']}.json"
        dest.write_text(json.dumps(record))
    assert confirmation(tmp_path, data) == data["confirmation"]
    record["runs"]["outer32"]["passed"]["fork"] = [0, 0]
    dest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="indices"):
        confirmation(tmp_path, data)
