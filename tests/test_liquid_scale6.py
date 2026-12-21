"""Coverage for both whole-model Unified BACA budgets."""

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V418
from dev_slm_liquid.contexts import Bank, Event, Evidence
from dev_slm_liquid.liquid import Calibration
from dev_slm_liquid.model import scratch
from dev_slm_liquid.scale6 import PAST, SIZES, TARGETS, build, components, history, memory_loss, metadata, restore


def test_wider_backbone_preserves_original_and_scales_every_major_component():
    rng = torch.random.get_rng_state()
    small, big = (build(k, 1701) for k in SIZES)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert _fingerprint(small) == _fingerprint(scratch(gain=0.125))
    a, b = components(small), components(big)
    assert sum(a.values()) == 1_992_584 and sum(b.values()) == 5_997_801
    assert b["core"] - a["core"] < (sum(b.values()) - sum(a.values())) * 0.30
    assert all(
        a[k] < b[k]
        for k in ("prelude", "embedder", "core", "coda", "pointer", "cell", "w_q_mem", "w_k_mem", "wm_refiner")
    )
    assert big.cfg.d_model == 512 and big.cfg.vocab_size == small.cfg.vocab_size == 8192
    assert big.counts()["train_total"] == sum(p.numel() for p in big.parameters()) == 6_456_553
    groups = [id(p) for group in big.parameter_groups_for_optim() for p in group]
    assert len(groups) == len(set(groups)) == len(list(big.parameters()))
    with pytest.raises(ValueError):
        scratch(size="6M", design=V418())
    with pytest.raises(ValueError):
        scratch(size="6M", arm="G")
    with pytest.raises(ValueError):
        scratch(size="7M")


def test_scaled_initial_and_trained_formats(tmp_path, monkeypatch):
    tok = tmp_path / "tok"
    tok.write_bytes(b"mock")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    path = tmp_path / "initial.pt"
    runtime.initialize(path, tok, size="6M", gain=0.125)
    model = runtime.load_initial(path, "BACA", size="6M", gain=0.125)
    with pytest.raises(ValueError):
        runtime.load_initial(path, "BACA", gain=0.125)
    payload = dict(meta=metadata(model, "6M"), weights=model.state_dict())
    trained = tmp_path / "trained.pt"
    torch.save(payload, trained)
    assert _fingerprint(model) == _fingerprint(restore(trained))
    payload["weights"]["cell.O.weight"][0, 0] += 1
    torch.save(payload, trained)
    with pytest.raises(ValueError, match="drift"):
        restore(trained)


def test_event_state_and_calibration_scale_with_model():
    model = build("6M", 1702)
    cell = model.cell
    assert cell.initial_state().shape == (64,)
    calibration = Calibration.fit(torch.rand(12, 64))
    bank = Bank(Scope("scale/test"), calibration=calibration)
    for n in range(2):
        bank.observe(cell, Evidence(Event(str(n), 0, 3), torch.randn(512), (), None))
    assert bank.current.h.shape == bank.current.trace.a.shape == calibration.strong.shape == (64,)
    assert cell.residual(bank.current.h).shape == (512,)
    with pytest.raises(ValueError):
        Calibration.fit(torch.rand(12, 63))


def test_memory_pages_are_row_local_and_strictly_earlier():
    batch = torch.arange(180).reshape(3, 60) + 32
    memory = history(batch[:, :PAST], "cpu")
    packed = memory.unique_ep_ids.flatten()[memory.chunk_tok_flat_idx]
    assert torch.equal(packed[:, 0], batch[:, :20])
    assert TARGETS == 32 * (1440 * 59 + 96 * 35)
    with pytest.raises(ValueError):
        history(batch, "cpu")


@pytest.mark.parametrize("size", SIZES)
def test_scores_match_and_cache_is_causal(size):
    model = build(size, 1701)
    x = torch.randint(16, 64, (2, 60))
    pages = history(x[:, :PAST], "cpu")
    with torch.inference_mode():
        a = memory_loss(model, x, pages)
        b = memory_loss(model, x, pages, split="development")
        torch.testing.assert_close(a, b)
        full = model.forward_logits(x[:, :12], num_loops=4)[0]
        prefix, cache, _ = model.forward_logits(x[:, :11], num_loops=4, use_cache=True)
        last = model.forward_logits(x[:, 11:12], past_cache=cache)[0]
        torch.testing.assert_close(full, torch.cat((prefix, last), 1), atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        memory_loss(model.train(), x, pages, split="development")


@pytest.mark.gpu
@pytest.mark.parametrize("size", SIZES)
def test_all_major_paths_receive_cuda_updates(size):
    model = build(size, 1701).cuda().train()
    params = model.inference_parameters()
    opt = torch.optim.AdamW(params, lr=0.001, fused=True)
    raw = torch.randint(16, 52, (4, 60))
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = memory_loss(model, raw.cuda(), history(raw[:, :PAST], "cuda"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
    for key in ("embedder", "prelude", "core", "coda", "pointer", "wm_refiner", "w_q_mem", "w_k_mem", "cell"):
        assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in getattr(model, key).parameters())
    assert model.cell.P.weight.grad.abs().sum() > 0


def test_comparison_rejects_mismatched_stream_or_invalid_joint_count():
    from dev_slm_liquid.scale6_eval import NEW, PANELS, SEEDS, aggregate

    def sample(seed):
        return dict(
            start="before",
            fingerprint="after",
            stream=str(seed),
            targets=TARGETS,
            loss_by_64=[1.0] * 24,
            seconds=12,
            peak_bytes=200,
            memory=dict(matched=4.0, rotated=5.0),
            two_tokens=4,
            language={
                k: dict(nll=5.0, correct=300, rotated_nll=6.0, rotated_correct=40)
                for k in ("confirm", "audit", "fresh")
            },
            wheels=dict.fromkeys(PANELS, 12),
            panels={k: {"4": [8, 4, 1, 1, 8], "solved": [1], "exact": [1]} for k in NEW},
        )

    seeds = {s: {size: sample(s) for size in SIZES} for s in SEEDS}
    scores = aggregate(seeds)
    assert scores["2M"] == scores["6M"]
    assert scores["6M"]["wheels"] == 108 and scores["6M"]["groups"] == [1, 1, 1]
    seeds[1701]["6M"]["stream"] = "different"
    with pytest.raises(ValueError, match="Unmatched"):
        aggregate(seeds)
    seeds[1701]["6M"] = sample(1701)
    seeds[1701]["6M"]["panels"][NEW[0]]["exact"] = [4]
    with pytest.raises(ValueError, match="Strict"):
        aggregate(seeds)


@pytest.mark.gpu
def test_6m_standard_training_runtime_and_recovery(tmp_path):
    from dev_slm.tokenizer import DevelopmentalTokenizer
    from dev_slm_liquid.stream import batch, trajectory

    tok = DevelopmentalTokenizer.train(
        ["Striped panel. At the lamp, I press red. The indicator is on."] * 20, vocab_size=512, min_frequency=2
    )
    delivery = batch(tok, [trajectory(tok, 4, "prefix_lm")])
    trainer = runtime.Joint(build("6M", 1701).cuda())
    stats = trainer.update([delivery], 4)
    assert stats["events"] > 0 and stats["branch_norm"] > 0
    path = tmp_path / "resume.pt"
    trainer.save(path)
    restored = runtime.Joint.restore(path, arm="BACA", stream=trainer.stream, device="cuda")
    assert restored.model.size == "6M" and restored.model.calibration.active.shape == (64,)
    assert _fingerprint(restored.model) == _fingerprint(trainer.model)
    assert restored.update([delivery], 4)["branch_norm"] > 0


def test_recorded_six_runs_and_architectures():
    from pathlib import Path

    from dev_slm_liquid.scale6_eval import SEEDS, aggregate
    from dev_slm_liquid.v5_report import read

    report = read(Path(__file__).resolve().parents[1] / "reports/bi_liquid_scale6.json")
    assert report["targets"] == TARGETS and report["steps"] == 1536 and report["loops"] == 4
    assert report["memory_targets"] == 8960 and report["story_targets"] == 16384
    assert report["wheel_pairs"] == 144 and len(set(report["held"].values())) == 3
    assert list(report["seeds"]) == list(map(str, SEEDS))
    assert report["results"] == aggregate(report["seeds"])
    for size in SIZES:
        saved = report["architecture"][size]
        meta = metadata(build(size, 1701), size)
        assert saved == {k: meta[k] for k in ("counts", "config", "components")}
    assert len({row["stream"] for pair in report["seeds"].values() for row in pair.values()}) == 3
