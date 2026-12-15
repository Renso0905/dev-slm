"""Test the random initialization, smaller topology and provenance checks for the M11 sweep."""

from dataclasses import asdict, replace

import pytest
import torch

from dev_slm.config import SCN_MODES, SCN_SMALL_LAYOUTS, estimate_recursive_params, scn_layout
from dev_slm.eval.m11_sweep import fixed_counts, verify_arm
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.model.cooperation import CooperativeBranch
from dev_slm.train.continuation import attach_scn, scratch_base, train


@pytest.mark.parametrize("percent", SCN_SMALL_LAYOUTS)
def test_small_layout_and_budget(percent):
    base, _ = scratch_base()
    n = sum(p.numel() for p in base.inference_parameters())
    assert n == 1_969_412
    for mode in SCN_MODES if percent else ("dynamic",):
        cfg = replace(base.cfg, scn_percent=percent, scn_mode=mode)
        singles, dual, quad, octo = scn_layout(percent, mode, cfg.d_ff)
        assert singles + 2 * dual + 4 * quad + 8 * octo == 320
        assert singles == 320 * (100 - percent) // 100
        branch = CooperativeBranch(256, percent, mode, d_ff=320) if percent else None
        if branch is not None:
            assert branch(torch.randn(2, 256), torch.randn(2, 320)).shape == (2, 256)
        added = sum(p.numel() for p in branch.parameters()) if branch else 0
        assert n + added == estimate_recursive_params(cfg)["inference_total"] < 2_000_000


def test_small_shared_initialization_and_reload(tmp_path):
    torch.manual_seed(1701)
    control, sha = scratch_base()
    torch.manual_seed(1701)
    branch, same = scratch_base()
    assert same == sha
    assert scratch_base()[1] != sha
    attach_scn(branch, 50)
    assert sum(p.numel() for p in branch.inference_parameters()) == 1_983_412
    for key, tensor in control.state_dict().items():
        assert torch.equal(tensor, branch.state_dict()[key])
    inputs = torch.arange(16).view(2, 8)
    with torch.no_grad():
        assert torch.equal(
            control.forward_logits(inputs, num_loops=3)[0], branch.forward_logits(inputs, num_loops=3)[0]
        )
        branch.core.scn.out.weight.normal_(std=0.1)
        path = tmp_path / "small.pt"
        torch.save(
            dict(arch="m3", tier=branch.cfg.tier, model_cfg=asdict(branch.cfg), model_state_dict=branch.state_dict()),
            path,
        )
        restored, _ = load_checkpoint_model(path)
        assert torch.equal(
            restored.forward_logits(inputs, num_loops=3)[0], branch.forward_logits(inputs, num_loops=3)[0]
        )


def test_scratch_rejects_unmatched_protocol_before_io(tmp_path):
    output = tmp_path / "missing"
    for kw in (dict(wm_rounds=3), dict(integrated=False)):
        with pytest.raises(ValueError, match="scratch comparison"):
            train(output, scratch_2m=True, curriculum="cue_diverse_bound", **kw)
    assert not output.exists()


def test_mislabeled_sweep_data():
    cfg = dict(
        scn_percent=50,
        scn_mode="dynamic",
        scn_lr_mult=1,
        seed=1701,
        tier="M11-2M-V8K",
        init_from_checkpoint=None,
        total_steps=512,
    )
    record = dict(
        checkpoint="abc", protocol=dict(tokenizer="def"), training=dict(config=cfg, total_tokens_seen=1572864)
    )
    diag = dict(checkpoint="abc", tokenizer="def", config=cfg, ablated={})
    verify_arm("small50", record, diag)
    with pytest.raises(ValueError, match="wrong tier"):
        verify_arm("p50", record, diag)
    with pytest.raises(ValueError, match="wrong capacity"):
        verify_arm("small0", record, diag)
    with pytest.raises(ValueError, match="stale"):
        verify_arm("small50", record, dict(diag, tokenizer="wrong"))
    with pytest.raises(ValueError, match="Incomplete cue"):
        fixed_counts(dict(cue_switching={}, link_switching={}))
