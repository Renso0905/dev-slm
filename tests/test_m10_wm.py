"""CPU unit tests for M10-WM iterative working memory and parameter-matched no-exchange control."""

from __future__ import annotations

from dataclasses import replace

import torch

from dev_slm.config import RECURSIVE_M3_TIERS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.model import RecursiveSLM
from dev_slm.train.continuation import prefix_targets


def _tiny_cfg(*, wm_rounds: int = 3, wm_exchange: bool = True) -> RecursiveSlmConfig:
    return RecursiveSlmConfig(
        tier="tiny-wm",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        lora_rank=4,
        vocab_size=256,
        max_seq_len=128,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
        loop_attn_res_window=4,
        wm_rounds=wm_rounds,
        wm_dim=16,
        wm_heads=2,
        wm_ff_dim=24,
        wm_exchange=wm_exchange,
    )


def test_10m_wm_param_accounting_and_exact_control_match():
    base_cfg = RECURSIVE_M3_TIERS["M3-10M-V8K"]
    wm_cfg = replace(base_cfg, wm_rounds=3, wm_exchange=True)
    ctrl_cfg = replace(base_cfg, wm_rounds=3, wm_exchange=False)

    wm_est = estimate_recursive_params(wm_cfg)
    ctrl_est = estimate_recursive_params(ctrl_cfg)
    assert wm_est["inference_total"] == ctrl_est["inference_total"]
    assert wm_est["inference_total"] < 10_000_000

    # Verify tiny model actual parameter count matches estimator exactly.
    t_wm = RecursiveSLM(_tiny_cfg(wm_rounds=3, wm_exchange=True))
    t_ctrl = RecursiveSLM(_tiny_cfg(wm_rounds=3, wm_exchange=False))
    n_wm = sum(p.numel() for p in t_wm.inference_parameters())
    n_ctrl = sum(p.numel() for p in t_ctrl.inference_parameters())
    assert n_wm == n_ctrl == estimate_recursive_params(_tiny_cfg(wm_rounds=3))["inference_total"]

    # Ensure every WM parameter is registered in parameter_groups_for_optim().
    muon, decay, no_decay = t_wm.parameter_groups_for_optim()
    optim_ids = {id(p) for p in (*muon, *decay, *no_decay)}
    assert {id(p) for p in t_wm.parameters()} == optim_ids


def test_exchange_vs_no_exchange_isolation_and_zero_init():
    torch.manual_seed(11)
    m_ex = RecursiveSLM(_tiny_cfg(wm_rounds=3, wm_exchange=True)).eval()
    m_no = RecursiveSLM(_tiny_cfg(wm_rounds=3, wm_exchange=False)).eval()
    m_no.load_state_dict(m_ex.state_dict(), strict=True)

    x = torch.randn(2, 8, 64)
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[:, 6:] = False
    q_ctx = torch.randn(2, 64)

    # Zero-initialized w_up preserves Stage-2 representation identically at step 0.
    with torch.no_grad():
        assert torch.allclose(m_ex.wm_refiner(x, valid, q_ctx), x, atol=1e-6)
        assert torch.allclose(m_no.wm_refiner(x, valid, q_ctx), x, atol=1e-6)

    # After non-zero weights in w_up: perturbing token 4 must affect token 0 ONLY when exchange=True.
    with torch.no_grad():
        torch.nn.init.normal_(m_ex.wm_refiner.w_up.weight, std=0.1)
        m_no.load_state_dict(m_ex.state_dict(), strict=True)

        x_pert = x.clone()
        x_pert[:, 4, :] += 2.5

        out_ex_a = m_ex.wm_refiner(x, valid, q_ctx)
        out_ex_b = m_ex.wm_refiner(x_pert, valid, q_ctx)
        out_no_a = m_no.wm_refiner(x, valid, q_ctx)
        out_no_b = m_no.wm_refiner(x_pert, valid, q_ctx)

        assert (out_ex_a[:, 0, :] - out_ex_b[:, 0, :]).abs().max().item() > 1e-4
        assert (out_no_a[:, 0, :] - out_no_b[:, 0, :]).abs().max().item() == 0.0
        # Padded invalid slots remain untouched.
        assert torch.allclose(out_ex_a[:, 6:, :], x[:, 6:, :], atol=1e-6)


def test_mem_query_len_prevents_future_label_leakage():
    torch.manual_seed(19)
    model = RecursiveSLM(_tiny_cfg(wm_rounds=2, wm_exchange=True)).eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.wm_refiner.w_up.weight, std=0.1)

    store = TokenIdEpisodicStore(max_episodes=4, key_dim=model.cfg.mem_key_dim)
    e0 = store.add_episode("a b c", (10, 11, 12))
    e1 = store.add_episode("c d e", (12, 13, 14))
    mem = pack_chunk_episodes(store, [[[e0, e1]]], chunk_size=20, k_mem=16, pad_id=2)

    reg_ids = (3, 4, 5, 6)
    win_a = torch.tensor([[20, 21, 22, 23, 24, 25, 30, 31, 32, 33]], dtype=torch.long)
    win_b = torch.tensor([[20, 21, 22, 23, 24, 25, 90, 91, 92, 93]], dtype=torch.long)
    in_a, lbl_a, allow_a = prefix_targets(win_a, reg_ids, prefix=6)
    in_b, lbl_b, allow_b = prefix_targets(win_b, reg_ids, prefix=6)
    q_len = in_a.shape[1] - lbl_a.shape[1] + 1  # strictly visible prefix + 4 registers

    with torch.no_grad():
        h_a, _, _ = model.forward_hidden(
            in_a, num_loops=2, attention_allow_mask=allow_a, mem_batch=mem, mem_query_len=q_len
        )
        h_b, _, _ = model.forward_hidden(
            in_b, num_loops=2, attention_allow_mask=allow_b, mem_batch=mem, mem_query_len=q_len
        )
    # Token-0 prediction position (index q_len - 1) must be identical regardless of future labels!
    assert torch.allclose(h_a[:, q_len - 1, :], h_b[:, q_len - 1, :], atol=1e-5)
