"""Fast CPU unit tests for M10 zero-retraining diagnostics and M9 endpoint audit."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dev_slm.config import RecursiveSlmConfig
from dev_slm.data.binding import HEADINGS
from dev_slm.data.curriculum import FRAMES
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES
from dev_slm.eval.binding_probe import FixedEvidence
from dev_slm.eval.m10_diagnostics import (
    NEUTRAL_CANDIDATES,
    audit_m9_accounts,
    forward_per_loop_last_logits,
    probe_bridge_linking,
    probe_cue_switching,
    probe_link_and_channel,
    score_prompt_choices,
    select_screened_pools,
)
from dev_slm.eval.prompts import format_choice_continuations
from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.memory import HELD_OUT_CHAIN_NODE_WORDS, TokenIdEpisodicStore
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer


def _tiny_tok_and_model() -> tuple[DevelopmentalTokenizer, RecursiveSLM]:
    corpus = [
        " ".join(_CANDIDATE_ENTITIES),
        " ".join(NEUTRAL_CANDIDATES),
        " ".join(h for pair in HEADINGS for h in pair),
        " ".join(f[0] for f in FRAMES),
        "We compared the two displays and copied the marks into a book. Reading from first to last, "
        "I began at otter and finished at badger. In the list from last to first, the ends were otter and badger. "
        "The strip from left to right started with otter and ended with badger. is left of. "
        "I read the marks in order, otter, badger. On the way back I saw badger, otter. "
        "The record began with otter and finished with badger. "
        "Question: Which word is the opposite of garden? Which word means the same as garden? "
        "Which comes right after garden? Which comes last after garden? Which comes before garden? "
        "garden is the opposite of letter. garden is near dance. garden comes before letter. Answer:\n",
    ] * 16
    tok = DevelopmentalTokenizer.train(corpus, vocab_size=1024, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny-test",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=2,
        head_dim=32,
        lora_rank=4,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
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
    )
    torch.manual_seed(7)
    model = RecursiveSLM(cfg).eval()
    return tok, model


def test_per_loop_logits_and_scoring_parity():
    tok, model = _tiny_tok_and_model()
    backend = TorchSlmEvalBackend(model, tok, device="cpu", eval_loops=4, use_cuda_graph=False, bind_evidence=True)
    fixed = FixedEvidence(model, tok, device="cpu", eval_loops=4, use_cuda_graph=False, bind_evidence=True)

    facts = ["garden comes before letter.", "letter comes before dance."]
    prompt = "Question: Which comes after garden?\nAnswer:"
    choices = ["letter", "dance"]

    store = TokenIdEpisodicStore(max_episodes=4, key_dim=model.cfg.mem_key_dim)
    for f in facts:
        store.add_episode(f, tok.encode(f))
    fixed.episodic_store = store
    ref_scores = fixed.score_continuations(prompt, format_choice_continuations(choices, boundary="\n"))

    res = score_prompt_choices(
        backend,
        prompt,
        choices,
        boundary="\n",
        facts=facts,
        channel="m5_bound",
        loops=4,
        record_loops=(1, 2, 4),
    )
    np.testing.assert_allclose(res["full_scores"], ref_scores, atol=1e-4)

    # Verify per-loop single-pass logits match standalone forward_logits at every depth.
    p_ids = tok.encode(prompt)
    prefix_t, prefix_mask = backend._build_prefix_ids_and_mask(p_ids)
    l_map, drifts = forward_per_loop_last_logits(
        model,
        prefix_t,
        attention_allow_mask=prefix_mask,
        enc_mem=None,
        record_loops=(1, 2, 4),
        use_bf16=False,
    )
    assert set(drifts.keys()) == {1, 2, 3, 4}
    for r in (1, 2, 4):
        with torch.no_grad():
            ref_l, _, _ = model.forward_logits(prefix_t, num_loops=r, attention_allow_mask=prefix_mask, use_cache=False)
        np.testing.assert_allclose(
            F.log_softmax(l_map[r][0], dim=-1).numpy(),
            F.log_softmax(ref_l[0, -1].float(), dim=-1).numpy(),
            atol=1e-4,
        )


def test_screened_pools_and_end_to_end_diagnostics():
    tok, model = _tiny_tok_and_model()
    pools = select_screened_pools(tok, banned=HELD_OUT_CHAIN_NODE_WORDS)
    assert len(pools["familiar"]) >= 6
    assert len(pools["fresh"]) >= 12
    assert set(pools["familiar"]).isdisjoint(pools["fresh"])
    assert set(pools["fresh"]).isdisjoint(HELD_OUT_CHAIN_NODE_WORDS)

    backend = TorchSlmEvalBackend(model, tok, device="cpu", eval_loops=2, use_cuda_graph=False, bind_evidence=True)

    aud = audit_m9_accounts(
        model, tok, torch.device("cpu"), pools=pools, groups_per_cell=1, record_loops=(1, 2), use_bf16=False
    )
    assert "familiar" in aud and "fresh" in aud
    assert "text_prefix" in aud["fresh"]["2_link"] and "m5_bound" in aud["fresh"]["2_link"]

    cue = probe_cue_switching(backend, fresh_pool=pools["fresh"], n_worlds=2)
    assert cue["opp_2link_base"]["m5_bound"]["pairs"] == 4
    assert cue["opp_2link_freq_equal"]["text_prefix"]["pairs"] == 4

    lnk = probe_link_and_channel(backend, fresh_pool=pools["fresh"], n_worlds=2)
    assert lnk["temporal_after"]["m5_bound"]["groups"] == 2
    assert lnk["opposition_coord"]["ordinary_retrieval"]["trials"] == 8

    br = probe_bridge_linking(backend, fresh_pool=pools["fresh"], n_worlds=2)
    assert br["m5_bound"]["rollback_max_abs_diff"] < 1e-5
    assert br["text_prefix"]["rollback_max_abs_diff"] < 1e-5
