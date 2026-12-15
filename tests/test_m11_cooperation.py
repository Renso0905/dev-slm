"""M11 shared-core topology, causal isolation, optimization and checkpoint compatibility."""

from dataclasses import asdict, replace
from itertools import combinations

import pytest
import torch

from dev_slm.config import RECURSIVE_M3_TIERS, SCN_LAYOUTS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.eval.m11 import GateTrace, ablated, paired_scores
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.model import RecursiveSLM
from dev_slm.model.cooperation import CooperativeBranch
from dev_slm.train.continuation import attach_scn
from dev_slm.train.optim import HybridMuonAdamW

BASE = RECURSIVE_M3_TIERS["M3-10M-V8K"]


def small():
    return RecursiveSLM(
        RecursiveSlmConfig(
            tier="scn-test",
            d_model=64,
            d_emb=16,
            d_ff=1408,
            n_q_heads=2,
            n_kv_heads=2,
            head_dim=32,
            vocab_size=128,
            lora_rank=4,
            use_context_gated_lora=True,
            use_loop_attn_res=True,
        )
    )


@pytest.mark.parametrize("percent,extra", [(0, 0), (25, 29424), (50, 42736), (75, 56160), (100, 69200)])
def test_population_and_actual_budget(percent, extra):
    cfg = replace(BASE, scn_percent=percent)
    model = RecursiveSLM(cfg)
    counts = estimate_recursive_params(cfg)
    assert counts["scn_params"] == extra
    assert counts["inference_total"] == sum(p.numel() for p in model.inference_parameters()) == 9868292 + extra
    assert counts["train_total"] == sum(p.numel() for p in model.parameters())
    assert counts["inference_total"] < 10_000_000
    assert model.prelude.scn is model.coda.scn is None
    if not percent:
        assert model.core.scn is None
        assert not any("scn" in k for k in model.state_dict())
        return
    singles, duals, quads, octos = SCN_LAYOUTS[percent]
    assert (1408 - singles) * 100 == percent * 1408
    start, edges = singles, []
    for width, count in ((2, duals), (4, quads), (8, octos)):
        for _ in range(count):
            edges.extend(combinations(range(start, start + width), 2))
            start += width
    assert start == 1408
    assert torch.equal(model.core.scn.indices.T, torch.tensor(edges))
    for mode in ("static", "dense", "quad"):
        branch = CooperativeBranch(512, percent, mode)
        total = sum(p.numel() for p in branch.parameters())
        assert total == estimate_recursive_params(replace(cfg, scn_mode=mode))["scn_params"]
        if mode == "quad":
            assert branch.layout == (singles, 0, (1408 - singles) // 4, 0)
        else:
            assert total == extra
        assert torch.count_nonzero(branch(torch.randn(2, 512), torch.randn(2, 1408))) == 0


def test_selective_edges_and_independent_features():
    torch.manual_seed(15)
    branch = CooperativeBranch(64, 50)
    static = CooperativeBranch(64, 50, "static")
    static.load_state_dict(branch.state_dict())
    context = torch.randn(2, 64)
    assert not torch.equal(*branch.gates(context))
    assert torch.equal(*static.gates(context))
    features = torch.randn(2, 1408)
    original = features.clone()
    gates = torch.zeros_like(branch.gates(context))
    # Select only the first pair of the first Quad. No other group can affect it.
    gates[0, 120] = 1
    joint = branch.interactions(features, gates)
    expected = features[0, 944:946].tanh().prod() * branch.strength[120] / (6**0.5)
    assert torch.count_nonzero(joint) == 1
    torch.testing.assert_close(joint[0, 120], expected)
    assert torch.equal(features, original)
    features[:, :704] += 100
    assert torch.equal(joint, branch.interactions(features, gates))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_upgrade_training_cache_and_reload(tmp_path, device):
    torch.manual_seed(33)
    model = small().eval().to(device)
    x = torch.randint(0, 128, (2, 8), device=device)
    old = model.state_dict()
    with torch.no_grad():
        baseline = model.forward_logits(x, num_loops=4)[0]
        attach_scn(model, 50)
        assert torch.equal(baseline, model.forward_logits(x, num_loops=4)[0])
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in old.items())
    branch = model.core.scn
    opt = HybridMuonAdamW(model, lr=0.00006, new_branch=branch, branch_lr_mult=10)
    opt.set_lr_multiplier(0.7)
    ids = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    new = {id(p) for p in branch.parameters()}
    for group in opt.adamw.param_groups:
        for p in group["params"]:
            assert group["lr"] == pytest.approx(0.7 * 0.00006 * (10 if id(p) in new else 1))

    model.train()
    for step in range(2):
        opt.zero_grad()
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            h = model.forward_hidden(x, num_loops=4, checkpoint_loops=True)[0]
            loss = model.embedder.project_logits(h).float().square().mean()
        loss.backward()
        assert branch.out.weight.grad.norm() > 0
        if step:
            for p in branch.parameters():
                assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
        opt.step()

    model.eval()
    path = tmp_path / "scn.pt"
    torch.save(dict(arch="m3", tier="scn-test", model_cfg=asdict(model.cfg), model_state_dict=model.state_dict()), path)
    restored, _ = load_checkpoint_model(path, device=device)
    with torch.no_grad():
        full = model.forward_logits(x, num_loops=4)[0]
        assert torch.equal(full, restored.forward_logits(x, num_loops=4)[0])
        prefix, cache, _ = restored.forward_logits(x[:, :-1], num_loops=4, use_cache=True)
        tail = restored.forward_logits(x[:, -1:], num_loops=4, past_cache=cache)[0]
        torch.testing.assert_close(torch.cat([prefix, tail], 1), full, atol=3e-5, rtol=3e-5)
        with ablated(restored):
            assert not torch.equal(full, restored.forward_logits(x, num_loops=4)[0])
        assert torch.equal(full, restored.forward_logits(x, num_loops=4)[0])


def test_invalid_combinations():
    for cfg in (
        replace(BASE, scn_percent=10),
        replace(BASE, scn_percent=50, wm_rounds=1),
        replace(BASE, scn_percent=50, d_ff=1472),
        replace(BASE, scn_mode="static"),
        replace(BASE, scn_mode="unknown"),
    ):
        with pytest.raises(ValueError):
            cfg.validate()


@pytest.mark.parametrize("mode", ["dynamic", "quad", "static", "dense"])
def test_eager_gate_trace_and_bf16_graph_inputs(mode):
    branch = CooperativeBranch(64, 50, mode)
    torch.nn.init.normal_(branch.out.weight, std=0.03)
    trace = GateTrace()
    with torch.no_grad(), trace.observe(branch):
        for n in (1, 1, 2, 2, 1, 1):
            out = branch(torch.randn(n, 4, 64).bfloat16(), torch.randn(n, 4, 1408).bfloat16())
            assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    result = trace.summarize(2)
    assert result["prompts"] == 2
    assert min(result["residual_rms"]) > 0
    if mode == "dense":
        assert "mean_gate" not in result
    else:
        assert (max(result["mean_edge_std_across_prompts"]) == 0) == (mode == "static")


def test_m11_pairing_checks_content_and_trials():
    record = dict(
        protocol={"seed": 42},
        training=dict(
            source_sha256="source",
            plan_sha256="plan",
            total_tokens_seen=100,
            config=dict(
                seed=1,
                total_steps=10,
                batch_size=1,
                history=640,
                prefix=64,
                target=384,
                memory_policy="m4_m7",
                lr=0.00006,
            ),
            curriculum=dict(mode="bound", exposure_sha256="same", packing_sha256="same"),
        ),
        rows=[dict(trial="trial", correct=1, chain_id="test", kind="mutual", hop=1)],
    )
    assert paired_scores(record, record)["all_53"]["combined"]["delta_pp"] == 0
    for field in ("exposure_sha256", "packing_sha256"):
        training = record["training"]
        other = dict(record, training=dict(training, curriculum={**training["curriculum"], field: "changed"}))
        with pytest.raises(ValueError, match=field):
            paired_scores(other, record)
    with pytest.raises(ValueError, match="Trial order"):
        paired_scores(dict(record, rows=[dict(record["rows"][0], trial="changed")]), record)


@pytest.mark.gpu
def test_cuda_graph_bf16_core_replay():
    from dev_slm.model.recursive import CUDAGraphEvalRunner

    model = small().cuda().eval()
    attach_scn(model, 50)
    torch.nn.init.normal_(model.core.scn.out.weight, std=0.03)
    runner = CUDAGraphEvalRunner(model)
    bucket = runner.get_prefill_bucket(16, with_mem=False)
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(1, 2, 16, 32, device="cuda", dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, 16, 16, device="cuda", dtype=torch.bfloat16)
    h = bucket.run(x, v0, mask, num_loops=3)[0]
    assert torch.isfinite(h).all()
    with torch.no_grad():
        model.core.scn.out.weight.zero_()
    assert not torch.equal(h, bucket.run(x, v0, mask, num_loops=3)[0])
