"""Scope, causal budget and isolation tests for the opt-in pass study."""

import json
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dev_slm_liquid.binding import V418
from dev_slm_liquid.model import scratch
from dev_slm_liquid.pass_eval import chain, extended
from dev_slm_liquid.pass_guard import bank_mode, build, compress, cost, install
from dev_slm_liquid.pass_report import advantage, gate
from dev_slm_liquid.pass_route import dispatch
from dev_slm_liquid.pass_train import ARMS, editable, restrict, schedule, signatures
from dev_slm_liquid.pass_transfer import counterfactual
from dev_slm_liquid.progress_v4110 import Cursor


def test_equal_compute_and_update_count():
    fixed, variable = schedule(False), schedule(True)
    assert len(fixed) == len(variable) == 64
    assert sum(fixed) == sum(variable) == 256
    assert set(fixed) == {4} and variable.count(8) == 16 and variable.count(2) == 32


def test_only_core_updates_and_extended_cursor_is_local():
    model = scratch("BACA", design=V418(), gain=0.125)
    model.cursor = Cursor("both", (3, 4, 5, 6))
    before = signatures(model)
    assert restrict(model, True) == 468448
    assert all(p.requires_grad == editable(k) for k, p in model.named_parameters())
    model.forward_hidden(torch.randint(16, 8192, (2, 12)), num_loops=8)[0].sum().backward()
    assert model.core.wq.weight.grad.abs().sum() > 0 and model.prelude.wq.weight.grad is None
    with torch.no_grad():
        model.core.wq.weight.add_(0.01)
    assert signatures(model)["outside"] == before["outside"] and signatures(model)["core"] != before["core"]
    assert extended(model).cursor.passes == 8 and model.cursor.passes == 4


def test_dispatch_per_row_never_deepens_unrecognized_or_short_questions():
    plan = SimpleNamespace(
        active=torch.tensor([[0, 1], [1, 0], [0, 1], [0, 1]], dtype=torch.bool), depth=torch.tensor([4, 6, 5, 6])
    )
    assert dispatch(plan, 4) == [4, 4, 8, 8]
    assert dispatch(None, 2) == [4, 4]


@pytest.mark.parametrize("depth", [5, 6])
def test_development_pairs_differ_only_in_order_or_facts(depth):
    for i in range(30):
        for left, right in [chain(i, depth, p) for p in ("screen", "confirm")] + [counterfactual(i, depth)]:
            assert left.scope.split == right.scope.split == "development"
            assert left.answer != right.answer
            if left.prompt == right.prompt:
                assert sum(a != b for a, b in zip(left.records, right.records, strict=True)) == 2
            else:
                assert sorted(left.prompt.split()) == sorted(right.prompt.split()) and left.records == right.records
            for row in (left, right):
                graph = {(r.split()[1], r.split()[2]): r.split()[-1][:-1] for r in row.records}
                path = row.prompt.split()[-depth - 1 :]
                answer = path[0]
                for predicate in path[1:]:
                    answer = graph[answer, predicate]
                assert answer == row.answer


def test_bank_context_guard_restores_ordinary_weights_on_copy_and_errors():
    model = nn.Linear(128, 128).eval()
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.weight[:4].add_(0.5)
        model.bias.add_(1)
    trained = model.weight.detach().clone()
    parts = build(model, reference)
    assert cost(parts) == 128 + 24 * 256
    with pytest.raises(ValueError, match="3M"):
        install(model, parts, 3000000)
    install(model, parts, 128 * 129)
    assert type(nn.Linear(1, 1)) is nn.Linear
    with pytest.raises(ValueError, match="frozen"), bank_mode(model):
        pass
    with torch.inference_mode():
        with pytest.raises(RuntimeError, match="abort"), bank_mode(model):
            torch.testing.assert_close(copy(model).weight, reference["weight"])
            torch.testing.assert_close(model.bias, reference["bias"])
            with pytest.raises(ValueError, match="frozen"), bank_mode(model):
                pass
            raise RuntimeError("abort")
        assert torch.equal(model.weight, trained)
        assert not torch.equal(model.bias, reference["bias"])
    with pytest.raises(ValueError):
        compress(torch.eye(5), 0)


def test_guard_validation_and_tiny_exact_correction():
    model = nn.Linear(2, 3, bias=False).eval()
    with pytest.raises(ValueError):
        install(model, {"weight": (torch.ones(2, 3),)}, 6)
    initial = model.weight.detach().clone()
    install(model, {"weight": compress(torch.ones(3, 2))}, 6)
    with torch.no_grad(), bank_mode(model):
        assert torch.equal(model.weight, initial + 1)
    assert torch.equal(model.weight, initial)


@pytest.mark.parametrize("shape", [(128, 64), (64, 128)])
def test_compression_retains_leading_subspace(shape):
    delta = torch.zeros(shape)
    delta.diagonal().copy_(torch.arange(64, 0, -1))
    left, right = compress(delta)
    assert left.shape == (shape[0], 24) and right.shape == (24, shape[1])
    expected = delta.clone()
    expected.diagonal()[24:] = 0
    torch.testing.assert_close(left @ right, expected)
    sparse = torch.zeros(shape)
    sparse[:, 0] = 1
    a, b = compress(sparse)
    assert torch.equal(a @ b, sparse)


def test_extra_depth_alone_cannot_qualify_as_learning():
    def row(a, b):
        return {"long": {k: {"scores": {"five": v, "six": v}} for k, v in (("wide4", a), ("wide8", b))}}

    reference = [row(2, 15)] * 3
    assert not advantage(reference, reference)["passed"]
    assert not advantage([row(2, 22), *reference[1:]], reference)["passed"]
    assert not advantage([row(3, 16)] * 3, reference)["passed"]
    assert advantage([row(2, 16)] * 3, reference)["passed"]
    with pytest.raises(ValueError):
        advantage(reference[:1], reference)


def test_checked_in_scorecard_and_strict_per_seed_rule():
    report = json.loads((Path(__file__).parents[1] / "reports/bi_liquid_passes.json").read_text())
    assert report["targets"] == 131072 and report["seeds"] == [1701, 1702, 1703]
    streams = set()
    valid = []
    for phase in ("screen", "confirm"):
        panel = report[phase]
        streams.update([panel["stream"], panel["held"]])
        runs = panel["runs"]
        assert set(runs) == {"frozen", *ARMS}
        for arm, rows in runs.items():
            assert [r["seed"] for r in rows] == report["seeds"]
            assert all(r.get("guard", r)["entries"] <= 3000000 for r in rows)
            if arm != "frozen":
                assert report["schedules"][arm] == list(schedule(ARMS[arm][1]))
        decisions = panel["decisions"]
        assert set(decisions) == {"protect", "variable", "both", "guard_control", "guard_variable"}
        for name, result in decisions.items():
            assert gate(runs, name.removeprefix("guard_"), name.startswith("guard_")) == result
        valid.append({k for k, v in decisions.items() if v["passes"]})
        runs["variable"][1]["guard"]["checks"]["capacity"] = 0
        assert 1702 in gate(runs, "variable", True)["failures"]["bank"]
    assert len(streams) == 4 and set(report["eligible"]) == valid[0] & valid[1]
    assert len(report["audit"]) == 8 and max(r["entries"] for r in report["audit"]) <= 3000000


@pytest.mark.gpu
@pytest.mark.parametrize("arm", list(ARMS))
def test_gpu_equal_pass_scope(monkeypatch, arm):
    from dev_slm_liquid import pass_train

    for key, value in dict(ROWS=8, STEPS=4, BATCH=2, WIDTH=12).items():
        monkeypatch.setattr(pass_train, key, value)
    model = scratch("BACA", design=V418(), gain=0.125)
    model.cell.binding.walk.stories = nn.Identity()
    model.cell.binding.walk.predicates = nn.Identity()
    states = []
    result = pass_train.train(
        model.cuda(), torch.randint(16, 8192, (8, 13), device="cuda"), arm, lambda step, m: states.append(step)
    )
    assert states == [1, 2, 3, 4]
    assert result["peak_bytes"] > 0 and sum(result["depths"]) == 16
    assert (result["before"]["outside"] == result["after"]["outside"]) == ARMS[arm][0]
    assert result["before"]["core"] != result["after"]["core"]
    assert torch.isfinite(model.core.wq.weight).all()
