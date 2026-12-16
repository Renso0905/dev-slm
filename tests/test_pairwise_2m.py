"""Phase 0 tooling for the from-scratch 2M pairwise test (issue 32)."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import torch

from dev_slm.config import DENSE_BASELINES, RECURSIVE_M3_TIERS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.data import DevelopmentalCollator, MemmapShardDataset, ShardWriter
from dev_slm.eval import chain_split, pairwise_2m
from dev_slm.model import DenseBaselineLM, RecursiveSLM
from dev_slm.train import HybridMuonAdamW, TrainConfig, train_loop
from dev_slm.train.branch_health import branch_health
from dev_slm.train.trainer import build_model_from_tier
from dev_slm.train.trainer import main as trainer_main

# ---------------------------------------------------------------- sizes and accounting


def test_2m_tier_has_every_10m_system_at_scratch_dimensions() -> None:
    small, large = RECURSIVE_M3_TIERS["M3-2M-V8K"], RECURSIVE_M3_TIERS["M3-10M-V8K"]
    changed = {"tier", "d_model", "d_emb", "d_ff", "n_q_heads", "lora_rank"}
    for field in RecursiveSlmConfig.__dataclass_fields__:
        if field not in changed:
            assert getattr(small, field) == getattr(large, field), field
    assert (small.d_model, small.d_emb, small.d_ff, small.n_q_heads, small.lora_rank) == (256, 64, 320, 4, 8)


@pytest.mark.parametrize(
    ("percent", "mode", "expected"),
    [(0, "dynamic", 1_969_412), (50, "dynamic", 1_983_412), (50, "dense", 1_983_412), (100, "dynamic", 1_989_492)],
)
def test_2m_arms_count_exactly_and_stay_under_budget(percent: int, mode: str, expected: int) -> None:
    cfg = replace(RECURSIVE_M3_TIERS["M3-2M-V8K"], scn_percent=percent, scn_mode=mode)
    assert estimate_recursive_params(cfg)["inference_total"] == expected < 2_000_000


def test_built_2m_arms_match_the_estimate() -> None:
    for mode in ("dynamic", "dense"):
        model = build_model_from_tier("m3", "M3-2M-V8K", vocab_size=8192, scn_percent=50, scn_mode=mode)
        assert sum(p.numel() for p in model.inference_parameters()) == 1_983_412
        assert model.core.scn is not None and model.core.scn.mode == mode
    assert build_model_from_tier("m3", "2M-V8K").core.scn is None


def test_dense_anchor_with_8k_vocabulary_stays_under_2m() -> None:
    model = DenseBaselineLM(DENSE_BASELINES["M0-2M-V8K"])
    assert model.cfg.vocab_size == 8192
    assert sum(p.numel() for p in model.inference_parameters()) == 1_952_641


def test_scratch_base_matches_the_2m_tier() -> None:
    from dev_slm.train.continuation import scratch_base

    model, _ = scratch_base()
    assert replace(model.cfg, tier="M3-2M-V8K") == RECURSIVE_M3_TIERS["M3-2M-V8K"]


def test_branch_is_only_wired_into_m3() -> None:
    with pytest.raises(ValueError, match="M3 core"):
        build_model_from_tier("m1", "2M", scn_percent=50)
    for argv in (["--arch", "m1", "--scn-percent", "50"], ["--scn-mode", "dense"]):
        with pytest.raises(SystemExit):
            trainer_main(["--shards-dir", "missing", "--out-dir", "unused", *argv])


# ---------------------------------------------------------------- branch health and optimizer


def _tiny_scn(mode: str = "dynamic") -> RecursiveSLM:
    torch.manual_seed(0)
    return RecursiveSLM(
        RecursiveSlmConfig(
            tier="tiny-scn",
            d_model=64,
            d_emb=16,
            d_ff=320,
            n_q_heads=2,
            n_kv_heads=1,
            lora_rank=4,
            head_dim=32,
            vocab_size=128,
            max_seq_len=64,
            scn_percent=50,
            scn_mode=mode,
        )
    )


def test_branch_health_reports_zero_output_then_growth() -> None:
    model = _tiny_scn()
    model.train()
    x = torch.randint(0, 128, (2, 16))
    start = branch_health(model, x, loops=3)
    assert start is not None and start["residual_rms"] == [0.0, 0.0, 0.0] and start["out_weight_rms"] == 0.0
    assert 0.0 < start["mean_gate"] < 0.5  # gate bias starts at -1
    assert {"gate_token_std", "gate_pass_std", "fraction_above_half"} <= start.keys()
    torch.nn.init.normal_(model.core.scn.out.weight, std=0.02)
    grown = branch_health(model, x, loops=3)
    assert grown is not None and min(grown["residual_rms"]) > 0.0
    assert model.training  # the probe restores the training mode


def test_branch_health_for_control_and_plain_models() -> None:
    dense = branch_health(_tiny_scn("dense"), torch.randint(0, 128, (1, 8)), loops=2)
    assert dense is not None and set(dense) == {"residual_rms", "out_weight_rms"}
    plain = build_model_from_tier("m3", "M3-2M-V8K")
    assert branch_health(plain, torch.randint(0, 8192, (1, 4)), loops=1) is None


def test_branch_gets_its_own_learning_rate_group() -> None:
    model = _tiny_scn()
    optim = HybridMuonAdamW(model, lr=1e-3, new_branch=model.core.scn, branch_lr_mult=3.0)
    branch_ids = {id(p) for p in model.core.scn.parameters()}
    for group in optim.adamw.param_groups:
        ids = {id(p) for p in group["params"]}
        assert ids <= branch_ids if group.get("lr_scale", 1.0) == 3.0 else not ids & branch_ids
    optim.set_lr_multiplier(0.5)
    scaled = [g["lr"] for g in optim.adamw.param_groups if g.get("lr_scale") == 3.0]
    assert scaled and all(lr == pytest.approx(1e-3 * 0.5 * 3.0) for lr in scaled)


def test_train_loop_logs_branch_health(tmp_path: Path) -> None:
    writer = ShardWriter(tmp_path / "shards", split="train", max_tokens_per_shard=10_000)
    writer.add_tokens([i % 120 + 7 for i in range(600)])
    ds = MemmapShardDataset(writer.finalize(), window_len=65)
    collator = DevelopmentalCollator(seq_len=64, reg_ids=(3, 4, 5, 6), mtp_k=4, seed=42)
    cfg = TrainConfig(
        arch="m3",
        tier="tiny-scn",
        seq_len=64,
        batch_size=2,
        total_steps=3,
        warmup_steps=1,
        decay_steps=1,
        r_train_min=2,
        r_train_max=3,
        ce_chunk_tokens=32,
        use_amp_bf16=False,
        log_every=1,
        scn_percent=50,
        scn_lr_mult=2.0,
    )
    summary = train_loop(_tiny_scn(), ds, collator, cfg, val_dataset=ds, device="cpu", out_dir=tmp_path / "run")
    health = [rec["scn"] for rec in summary["history"]]  # type: ignore[index, union-attr]
    assert len(health) == 3 and all(len(h["residual_rms"]) == 3 for h in health)
    assert health[-1]["out_weight_rms"] > 0.0  # the zero-initialized output moved
    assert summary["param_accounting"]["scn_params"] > 0  # type: ignore[index]
    saved = json.loads((tmp_path / "run" / "train_summary.json").read_text(encoding="utf8"))
    assert saved["config"]["scn_percent"] == 50


# ---------------------------------------------------------------- chain split


def test_split_alternates_within_each_frame() -> None:
    chains = [(f"a{i}", "alpha") for i in range(5)] + [(f"b{i}", "beta") for i in range(4)]
    split = chain_split.make_split(chains)
    assert split == chain_split.make_split(list(reversed(chains)))  # order-free
    assert sum(c.startswith("a") for c in split["decide"]) == 3
    assert sum(c.startswith("a") for c in split["confirm"]) == 2
    assert sum(c.startswith("b") for c in split["decide"]) == 2
    assert not set(split["decide"]) & set(split["confirm"])


def test_committed_split_is_balanced_and_disjoint(tmp_path: Path) -> None:
    data = chain_split.load_split()
    assert (len(data["decide"]), len(data["confirm"])) == (27, 26)
    for half in ("decide", "confirm"):
        assert sum(data["counts_by_frame"][half].values()) == len(data[half])
    crlf = tmp_path / "crlf.json"
    unix = chain_split.SPLIT_PATH.read_bytes().replace(bytes([13, 10]), bytes([10]))
    crlf.write_bytes(unix.replace(bytes([10]), bytes([13, 10])))
    assert chain_split.split_sha256(crlf) == chain_split.split_sha256()


@dataclass(frozen=True)
class _Episode:
    chain_id: str


@dataclass(frozen=True)
class _Suite:
    seed: int
    eval_rungs: dict[str, tuple[_Episode, ...]]


def test_filter_suite_keeps_only_the_chosen_chains() -> None:
    split = {"decide": ["a", "b"], "confirm": ["c"]}
    suite = _Suite(42, {"r1": (_Episode("a"), _Episode("c")), "r2": (_Episode("b"), _Episode("c"), _Episode("a"))})
    decide = chain_split.filter_suite(suite, "decide", split)
    assert [e.chain_id for e in decide.eval_rungs["r2"]] == ["b", "a"] and decide.seed == 42
    assert chain_split.filter_suite(suite, "all", split) is suite
    with pytest.raises(ValueError, match="No confirm"):
        chain_split.filter_suite(
            _Suite(1, {"r1": (_Episode("a"),), "r2": (_Episode("b"), _Episode("c"))}), "confirm", split
        )
    with pytest.raises(ValueError, match="no longer match"):
        chain_split.filter_suite(_Suite(1, {"r1": (_Episode("a"),)}), "decide", split)
    with pytest.raises(ValueError, match="Unknown"):
        chain_split.filter_suite(suite, "both", split)


def test_committed_split_matches_entailment_lab() -> None:
    pytest.importorskip("entailment_lab")
    chains = chain_split.held_out_chains()
    assert len(chains) == 53
    data = chain_split.load_split()
    assert {k: data[k] for k in ("decide", "confirm")} == chain_split.make_split(chains)
    assert data == chain_split.describe(chains, chain_split.make_split(chains))


# ---------------------------------------------------------------- orchestration


def test_every_stage_of_a_branch_arm_carries_the_branch() -> None:
    steps = pairwise_2m.steps_for(Path("root"), "dense50", 1701, 0.2)
    assert [done.parent.name for done, _, _ in steps] == ["pretrain", "stage2", "curriculum", "decide"]
    pretrain, stage2 = steps[0][2], steps[1][2]
    for args in (pretrain, stage2):
        assert args[-4:] == ["--scn-percent", "50", "--scn-mode", "dense"]
        assert "--tier" in args and args[args.index("--tier") + 1] == "M3-2M-V8K"
    assert pretrain[pretrain.index("--total-steps") + 1] == "3052"
    assert stage2[stage2.index("--total-steps") + 1] == "610"
    assert stage2[stage2.index("--init-from-checkpoint") + 1] == str(
        Path("root/dense50/s1701/pretrain/checkpoint_final.pt")
    )
    assert "--scn-percent" not in steps[2][2]  # the curriculum inherits the branch from Stage 2
    assert steps[3][2][-2:] == ["--chains", "decide"]


def test_anchor_arm_skips_memory_stages() -> None:
    steps = pairwise_2m.steps_for(Path("root"), "m0", 1701, 1.0)
    assert len(steps) == 2 and all("--store-dir" not in args for _, _, args in steps)
    assert steps[0][2][steps[0][2].index("--total-steps") + 1] == str(pairwise_2m.PRETRAIN_STEPS)


def test_plan_prints_only_missing_steps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    done = tmp_path / "baseline" / "s1701" / "pretrain" / "checkpoint_final.pt"
    done.parent.mkdir(parents=True)
    done.write_bytes(b"")
    pairwise_2m.run(tmp_path, ["baseline"], [1701], 0.2, dry=True)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and "stage2" in lines[0]


def test_compare_applies_twice_the_pooled_sd() -> None:
    assert pairwise_2m.compare([10, 12], [10], True)["verdict"].startswith("pending")
    result = pairwise_2m.compare([20, 22, 24], [10, 12, 14], True)
    assert result["pooled_sd"] == pytest.approx(2.0) and result["verdict"] == "beats"
    assert pairwise_2m.compare([13, 15, 17], [10, 12, 14], True)["verdict"] == "does not beat"
    assert pairwise_2m.compare([3.0, 3.1], [3.5, 3.6], False)["verdict"] == "beats"  # lower loss wins


def _fake_run(base: Path, complete: int, loss: float, answers: int) -> None:
    for stage, value in (("pretrain", loss + 1), ("stage2", loss), ("curriculum", loss + 0.1)):
        (base / stage).mkdir(parents=True)
        summary = {"status": "completed", "val_loss": value, "inference_params": 1, "history": []}
        (base / stage / "train_summary.json").write_text(json.dumps(summary), encoding="utf8")
    (base / "decide").mkdir()
    probes = {
        "cue_switching": {"c": {"complete_cue_pairs_full": complete - 1, "derived_correct": 5}},
        "link_switching": {"l": {"complete_groups": 1}},
    }
    (base / "decide" / "diagnostics.json").write_text(json.dumps({"intact": probes}), encoding="utf8")
    rows = [{"correct": int(i < answers), "kind": "mutual" if i % 2 else "combinatorial"} for i in range(10)]
    record = {"rows": rows, "passed_rungs": 0, "protocol": {"chains": "decide"}}
    (base / "decide" / "candidate.json").write_text(json.dumps(record), encoding="utf8")


def test_collect_scores_runs_and_applies_the_rule(tmp_path: Path) -> None:
    values = {"baseline": (10, 3.0, 4), "dense50": (11, 3.0, 4), "pairwise50": (20, 3.0, 5)}
    for arm, (complete, loss, answers) in values.items():
        for offset, seed in enumerate((1701, 1702)):
            _fake_run(pairwise_2m.run_dir(tmp_path, arm, seed), complete + offset, loss + offset / 100, answers)
    result = pairwise_2m.collect(tmp_path, list(pairwise_2m.ARMS), [1701, 1702])
    run = result["runs"]["pairwise50"]["1701"]
    assert run["fixed_evidence"]["intact"] == {"cue_pairs": 19, "link_groups": 1, "complete": 20, "derived_correct": 5}
    assert run["mode_b_decide"]["total"] == 5 and run["mode_b_decide"]["chains"] == "decide"
    assert result["arms"]["baseline"]["fixed_evidence_complete"]["mean"] == 10.5
    decision = result["decision"]
    assert decision["fixed_evidence_complete"]["passes"] and decision["pairwise_supported"]
    assert not decision["stage2_val_loss"]["passes"]
    assert "m0" not in result["runs"]


def test_confirm_refuses_before_decide(tmp_path: Path) -> None:
    (tmp_path / "baseline" / "s1701").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no decide results"):
        pairwise_2m.confirm(tmp_path, ["baseline"], [1701])
