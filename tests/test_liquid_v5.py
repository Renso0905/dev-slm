"""Fast tensor, protocol and anti-leakage checks for the isolated v5 study."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.model.layers import TiedFactorizedEmbedding
from dev_slm_liquid.binding import V418
from dev_slm_liquid.model import scratch
from dev_slm_liquid.v5_methods import (
    RECIPES,
    CoreUpdate,
    Curriculum,
    DepthMixer,
    auxiliary_loss,
    make_optimizer,
    top_loss,
)
from dev_slm_liquid.v5_reader import Reader
from dev_slm_liquid.v5_report import COMBINED, FOLLOWUP, MEMORY, SAFETY, check_reader, check_run, gate
from dev_slm_liquid.v5_train import budget, configure


@pytest.mark.parametrize("method", ["vs", "nsr", "mona"])
def test_core_proxy_two_steps(method):
    g = torch.tensor([[1.0, 0.0], [-1.0, 2.0]])
    h = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    state = {}
    CoreUpdate.proxy(g, state, method, 0.5)
    result = CoreUpdate.proxy(h, state, method, 0.5)
    if method == "mona":
        expected = 0.5 * 1.1 * g + h + (0.09 * g + 0.1 * (h - g))
    else:
        variance = (0.125 * g.square() + 0.25 * (0.5 * g - h).square()) / 0.75
        look = h + (0.25 * g + 0.5 * h) / 0.75
        denom = variance if method == "vs" else look.square() + 1000 * variance
        expected = look / (denom + 1e-8).sqrt()
    torch.testing.assert_close(expected, result)
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("name", ["vs_top", "nsr_soft", "mona_soft"])
def test_matrix_update_partition_and_roundtrip(name):
    model = scratch("BACA", design=V418(), gain=0.125)
    model.depth_mixer = DepthMixer()
    opt = make_optimizer(model, RECIPES[name], 4e-4)
    params = [p for part in (opt.muon, opt.columns, opt.adamw) for g in part.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert set(opt.muon.param_groups[0]["params"]) == set(model.core.muon_parameters())
    p = model.core.wq.weight
    before = p.detach().clone()
    p.grad = torch.randn_like(p)
    opt.set_lr_multiplier(0.5)
    opt.step()
    assert not torch.equal(p, before)
    restored = make_optimizer(model, RECIPES[name], 4e-4)
    restored.load_state_dict(opt.state_dict())
    assert restored.muon.param_groups[0]["lr"] == 2e-4
    assert restored.muon.state[p]["step"] == 1


def test_depth_zero_start_causality_gradients_and_seed(monkeypatch):
    from dev_slm_liquid import v5_train

    m = scratch("BACA", design=V418(), gain=0.125)
    ids = torch.randint(16, 100, (2, 9))
    with torch.no_grad():
        initial = m.forward_hidden(ids, num_loops=4)[0]
    monkeypatch.setattr(v5_train, "count", lambda model: None)
    configure(m, RECIPES["depth"])
    starting = m.depth_mixer.down.weight.detach().clone()
    mixed = m.forward_hidden(ids, num_loops=4)[0]
    torch.testing.assert_close(initial, mixed, rtol=0, atol=0)
    assert m.counts()["inference_total"] == sum(p.numel() for p in m.parameters())
    mixed[0, 3, 0].backward()
    assert m.depth_mixer.up.weight.grad.abs().sum() > 0
    with torch.no_grad():
        m.depth_mixer.up.weight.normal_()
        changed = ids.clone()
        changed[0, 5:] = 17
        changed[1] = 18
        a = m.forward_hidden(ids, num_loops=4)[0]
        b = m.forward_hidden(changed, num_loops=4)[0]
        torch.testing.assert_close(a[0, :5], b[0, :5])
    m2 = scratch("BACA", design=V418(), gain=0.125)
    torch.rand(21)
    configure(m2, RECIPES["nsr_soft"])
    assert torch.equal(starting, m2.depth_mixer.down.weight)


def test_budget_counts_buffers_and_auxiliary_weights():
    m = nn.Linear(3, 2)
    m.cell = SimpleNamespace(
        binding=SimpleNamespace(walk=SimpleNamespace(stories=nn.BatchNorm1d(2), predicates=nn.BatchNorm1d(3)))
    )
    assert budget(m, nn.Linear(2, 1)) == dict(neural=8, tables=12, auxiliary=3, total=23)
    with torch.device("meta"):
        too_large = nn.Linear(3000, 1000)
    with pytest.raises(ValueError, match="3M"):
        budget(m, too_large)


def test_curriculum_feedback_changes_order_without_changing_exposure():
    data = torch.arange(64.0).flip(0).view(32, 2)
    a, b = Curriculum(data, 2), Curriculum(data, 2)

    def play(plan, loss):
        seen = []
        for step in range(plan.steps):
            j, batch = plan.next(step)
            seen.extend(batch.tolist())
            plan.observe(j, loss)
        return seen

    x = play(a, 0)
    y = play(b, 1000)
    assert x != y and sorted(x) == sorted(y) == list(range(32))
    with pytest.raises(ValueError):
        Curriculum(data[:30], 2)


def test_top_uses_first_occurrence_and_truncates_at_end():
    logits = torch.randn(1, 3, 4, requires_grad=True)
    labels = torch.tensor([[1, 2, 1]])
    logp = logits.log_softmax(-1)[0]
    w = torch.tensor([0.0, -1.0]).softmax(0)
    exact = -(logp[0, [1, 2]] @ w + logp[1, [2, 1]] @ w + logp[2, 1]) / 3
    torch.testing.assert_close(top_loss(logits, labels), exact)


@pytest.mark.parametrize("kind", ["mtp", "soft", "top"])
def test_future_only_enters_auxiliary_targets(kind):
    embed = TiedFactorizedEmbedding(32, 8, 16)
    head = nn.Linear(16, 8, bias=False)
    h = torch.randn(2, 6, 16, requires_grad=True)
    y = torch.randint(0, 32, (2, 6))
    loss = auxiliary_loss(kind, head, embed, h, y)
    if kind == "soft":
        expected = (
            F.kl_div(
                F.linear(head(h[:, :-1]), embed.emb.weight).log_softmax(-1),
                embed.project_logits(h[:, 1:]).softmax(-1),
                reduction="sum",
            )
            / 10
        )
        torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(loss) and head.weight.grad.norm() > 0 and h.grad[:, :-1].norm() > 0
    if kind != "top":
        assert torch.count_nonzero(h.grad[:, -1]) == 0
    assert all(p.grad is None for p in embed.parameters())


def test_route_boolean_visibility_fallback_and_cache_depth():
    class Cursor:
        def plan(self, walk, mem, ids, length, mask):
            assert mask.shape == (1, 1, 4, 4)
            assert mask[0, 0, 0, 0] == 0 and mask[0, 0, 0, 1].isneginf()
            return SimpleNamespace(active=mem, depth=torch.tensor([1, 3]))

    def forward_hidden(x, **kwargs):
        return None, None, kwargs["num_loops"]

    m = SimpleNamespace(
        training=False,
        cursor=Cursor(),
        cell=SimpleNamespace(binding=SimpleNamespace(walk=None)),
        forward_hidden=forward_hidden,
    )
    reader = Reader(m, "route")
    x = torch.zeros((2, 4), dtype=torch.long)
    mask = torch.ones((4, 4), dtype=torch.bool).tril()
    active = torch.ones_like(x, dtype=torch.bool)
    assert reader.options(x, active, mask) == dict(num_loops=3)
    assert Reader(m, "halt").options(x, active, mask)["r_min"] == 3
    active[0, -1] = False
    assert reader.options(x, active, mask) == dict(num_loops=4)
    assert (
        reader.forward_hidden(x, pointer_features=True, encoded_mem=active, past_cache=SimpleNamespace(num_loops=2))[2]
        == 2
    )
    assert reader.forward_hidden(x, num_loops=4)[2] == 4


def test_gate_rejects_a_single_seed_or_frozen_memory_loss_and_timing_regression():
    def row(n):
        mode = dict(correct=dict(fork=n, sees=n, observes=n), seconds=1, safety=SAFETY.copy())
        return dict(memory=MEMORY.copy(), modes={"4": mode}, seconds=1, nll=6, peak_bytes=100)

    baseline = [row(10) for _ in range(3)]
    frozen = deepcopy(baseline)
    trial = [row(11) for _ in range(3)]
    assert not gate(trial, "4", baseline, frozen)["eligible"]
    for x in trial:
        x["seconds"] = 0.9
    assert gate(trial, "4", baseline, frozen)["eligible"]
    trial[1]["memory"]["capacity"] -= 1
    baseline[1]["memory"]["capacity"] -= 1
    result = gate(trial, "4", baseline, frozen)
    assert not result["eligible"] and result["regressions"] == {1702: ["capacity"]}
    trial[1]["memory"]["capacity"] += 1
    trial[0]["modes"]["4"]["correct"]["fork"] = 6
    assert not gate(trial, "4", baseline, frozen)["eligible"]


def test_reject_noop_adaptive_comparison():
    result = dict(
        passed={k: [1] for k in ("fork", "sees", "observes", "single")},
        seconds={k: 1 for k in ("fork", "sees", "observes", "single")},
        safety=SAFETY,
        passes={"4": 192},
    )
    check_reader(result, "4")
    with pytest.raises(ValueError, match="actual pass"):
        check_reader(result, "route")


def test_published_decisions_recompute_from_each_seed():
    report = json.loads((Path(__file__).parents[1] / "reports/bi_liquid_v5.json").read_text())
    assert report["recipes"] == {k: asdict(v) for k, v in RECIPES.items()}
    assert report["seeds"] == [1701, 1702, 1703]
    assert report["width"] * report["windows"] == 131072
    assert report["memory_limits"] == MEMORY and report["safety_limits"] == SAFETY
    assert report["exploratory_pair"] == "rho_depth"
    assert len({report[p][k] for p in ("screen", "confirmation") for k in ("train", "held")}) == 4
    passed = []
    for phase in ("screen", "confirmation"):
        rows = report[phase]["runs"]
        names = set(RECIPES) if phase == "screen" else {"outer32", *COMBINED, *FOLLOWUP}
        assert {"frozen", *names} <= set(rows)
        expected = {}
        for name, runs in rows.items():
            if name == "frozen":
                continue
            assert max(r["entries"] for r in runs) <= 3_000_000
            for mode in ("4", "route"):
                if (name, mode) != ("outer32", "4"):
                    expected[f"{name}/{mode}"] = gate(runs, mode, rows["outer32"], rows["frozen"])
        assert json.loads(json.dumps(expected)) == report[phase]["decisions"]
        passed.append({k for k, v in expected.items() if v["eligible"] and not k.startswith("rho_depth/")})
    assert set(report["retained"]) == passed[0] & passed[1]


def test_controlled_exposure_and_depth_seed_checks():
    t = dict(
        seconds=10.0,
        reference_seconds=1.0,
        peak_bytes=100,
        positions=131072,
        steps=64,
        order="changed",
        entries=dict(neural=2017857, tables=446618, auxiliary=16384, total=2480859),
    )
    record = dict(
        arm="vs_top",
        seed=1701,
        depth_seed=1903,
        phase="screen",
        initial="original",
        fingerprint="changed",
        recipe=asdict(RECIPES["vs_top"]),
        stream="train",
        holdout="held",
        training=t,
        held=dict(tokens=16384, nll=5.0),
    )

    def check(row):
        return check_run(row, "vs_top", 1701, "screen", "original", ("train", "held"))

    assert check(record)["entries"] == 2480859
    for patch in (
        dict(depth_seed=1904),
        dict(initial="other"),
        dict(holdout="train"),
        dict(training={**t, "positions": 131073}),
        dict(training={**t, "reference_seconds": 0.0}),
        dict(training={**t, "peak_bytes": float("nan")}),
    ):
        with pytest.raises(ValueError):
            check({**record, **patch})


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["vs_top", "nsr_soft", "mona_soft"])
def test_combined_cuda_update(monkeypatch, name):
    from dev_slm_liquid import v5_train

    for key, value in dict(ROWS=8, BATCH=2, STEPS=4, WIDTH=12).items():
        monkeypatch.setattr(v5_train, key, value)
    m = scratch("BACA", design=V418(), gain=0.125)
    m.depth_mixer = DepthMixer()
    # Fixture supplies no precomputed lexical bank. Only text is used during training.
    m.cell.binding.walk.stories = nn.Identity()
    m.cell.binding.walk.predicates = nn.Identity()
    m.cuda()
    before = m.core.wq.weight.detach().clone()
    metrics = v5_train.train(m, torch.randint(16, 8192, (8, 13)), RECIPES[name])
    assert not m.training and metrics["positions"] == 96
    assert metrics["reference_seconds"] > 0 and metrics["peak_bytes"] > 0
    assert not torch.equal(m.core.wq.weight, before)
    assert m.depth_mixer.up.weight.abs().sum() > 0
    assert torch.isfinite(torch.cat([p.flatten() for p in m.parameters()])).all()
