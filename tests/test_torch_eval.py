"""Tests for TorchSlmEvalBackend parity (KV-cached scoring vs full pass) and live entailment-lab run."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dev_slm.config import RecursiveSlmConfig
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.eval import (
    TorchSlmEvalBackend,
    extract_episodic_query_text,
    load_checkpoint_model,
    run_five_pillar_eval,
)
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

_MINI_CORPUS = [
    "The bear is bigger than wolf . The wolf is bigger than fox .",
    "The cat sat on the mat near the park and saw a dog.",
    "Find the uppercase letter double-u and lowercase letter aitch.",
] * 25


def test_torch_backend_cached_choice_scoring_matches_uncached_full_forward() -> None:
    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
    )
    model = RecursiveSLM(cfg).eval()
    backend = TorchSlmEvalBackend(model, tok, device="cpu", eval_loops=4, use_prefix_lm=True, use_amp_bf16=False)

    prompt = "TASK: MUTUAL ENTAILMENT\nSAMPLE: wolf\nARRAY:\n1. bear\n2. firefighter\nANSWER:"
    continuations = (" bear\n", " firefighter\n", " >>\n")
    cached_scores = backend.score_continuations(prompt, continuations)

    # Compare against exact uncached full-sequence Prefix-LM forward pass for each candidate.
    prompt_ids = tok.encode(prompt)
    p_len = len(prompt_ids)
    prefix = [*prompt_ids, *tok.reg_ids]
    uncached_scores: list[float] = []
    with torch.no_grad():
        for cont in continuations:
            full_no_reg = tok.encode(prompt + cont)
            cont_ids = full_no_reg[p_len:]
            seq = [*prefix, *cont_ids]
            inp = torch.tensor([seq[:-1]], dtype=torch.long)
            allow = torch.from_numpy(build_prefix_lm_allow_mask(len(seq) - 1, p_len))
            logits, _, _ = model.forward_logits(inp, num_loops=4, attention_allow_mask=allow)
            log_probs = F.log_softmax(logits[0].float(), dim=-1)
            start = len(prefix) - 1
            total = sum(float(log_probs[start + i, tid].item()) for i, tid in enumerate(cont_ids))
            uncached_scores.append(total)

    for c_s, u_s in zip(cached_scores, uncached_scores, strict=True):
        assert c_s == pytest.approx(u_s, abs=1e-4)


def test_torch_backend_live_entailment_lab_smoke_eval(tmp_path: Path) -> None:
    pytest.importorskip("entailment_lab")
    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=512,
    )
    model = RecursiveSLM(cfg).eval()
    backend = TorchSlmEvalBackend(model, tok, device="cpu", eval_loops=3, use_prefix_lm=True, use_amp_bf16=False)

    out_path = tmp_path / "m1_tiny_scorecard.json"
    card = run_five_pillar_eval(
        backend,
        agent_name="m1_tiny_untrained_smoke",
        seed=42,
        quick=True,
        max_items_per_rung=1,
        num_shots=2,
        include_premises=False,
        out_path=out_path,
    )
    assert out_path.exists()
    mastery = card["pillars"]["3_benchmark_mastery"]
    assert set(mastery.keys()) == {"vpmts", "vpmts_sorting", "lrffc", "intraverbal", "reading", "entailment"}
    assert "strictly_isolated_48_chains" in mastery["entailment"]["isolation_breakdown"]


def test_extract_episodic_query_text_boosts_sample_and_strips_boilerplate() -> None:
    prompt = (
        "TASK: COMBINATORIAL ENTAILMENT\n"
        "FRAME: comparative\n"
        "RELATION: bigger\n"
        "SAMPLE: bear\n"
        "ARRAY:\n1. fox\n2. wolf\nANSWER:"
    )
    q = extract_episodic_query_text(prompt)
    assert "TASK" not in q and "FRAME" not in q and "RELATION" not in q and "ARRAY" not in q
    assert q.split().count("bear") == 3

    reading_prompt = "TASK: READING\nCUE: Find the uppercase letter for double-u\nARRAY:\n1. W\n2. M\nANSWER:"
    rq = extract_episodic_query_text(reading_prompt)
    assert "double-u" in rq
    assert "Find the uppercase" not in rq


def test_torch_backend_prelude_embeddings_dense_multihop_and_checkpoint_reload(tmp_path: Path) -> None:
    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_m3",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
    )
    model = RecursiveSLM(cfg).eval()
    store = TokenIdEpisodicStore(max_episodes=64, key_dim=16)
    store.ingest_texts(
        [
            "bear is bigger than wolf .",
            "wolf is bigger than fox .",
            "fox is bigger than cat .",
        ],
        tok,
    )
    model.refresh_store_dense_keys(store, device="cpu", pad_id=tok.pad_id)
    assert store.num_dense_keys == len(store)

    backend_pre = TorchSlmEvalBackend(
        model,
        tok,
        device="cpu",
        eval_loops=4,
        use_amp_bf16=False,
        episodic_store=store,
        embed_layer="prelude",
        use_dense_retrieval=True,
        use_cumulative_multihop=True,
    )
    backend_coda = TorchSlmEvalBackend(
        model,
        tok,
        device="cpu",
        eval_loops=4,
        use_amp_bf16=False,
        embed_layer="coda",
    )

    scores = backend_pre.score_continuations(
        "TASK: COMBINATORIAL\nSAMPLE: bear\nARRAY:\n1. cat\n2. dog\nANSWER:",
        (" cat\n", " dog\n"),
    )
    assert len(scores) == 2 and all(np.isfinite(s) for s in scores)
    assert len(backend_pre.last_retrieved_episodes) >= 2

    emb_pre = backend_pre.embed_words(["bear", "wolf"], prompt="Sort these words: bear wolf fox.")
    emb_coda = backend_coda.embed_words(["bear", "wolf"], prompt="Sort these words: bear wolf fox.")
    assert emb_pre.shape == (2, 64) and emb_coda.shape == (2, 64)
    assert not np.allclose(emb_pre, emb_coda)

    # Checkpoint roundtrip via load_checkpoint_model.
    ckpt_path = tmp_path / "m3_tiny.pt"
    torch.save(
        {
            "arch": "m3",
            "tier": "tiny_m3",
            "model_cfg": asdict(cfg),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    reloaded, _ = load_checkpoint_model(ckpt_path, device="cpu")
    assert isinstance(reloaded, RecursiveSLM)
    assert reloaded.cfg == cfg


def test_legacy_checkpoint_config_compatibility_without_tier1_flags(tmp_path: Path) -> None:
    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    legacy_cfg = RecursiveSlmConfig(
        tier="legacy_m3",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=tok.vocab_size,
        max_seq_len=128,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
    )
    model = RecursiveSLM(legacy_cfg).eval()
    legacy_dict = asdict(legacy_cfg)
    for new_key in (
        "use_gated_attention",
        "use_canon_layers",
        "canon_kernel_size",
        "use_loop_attn_res",
        "loop_attn_res_window",
    ):
        legacy_dict.pop(new_key, None)

    ckpt_path = tmp_path / "legacy_ckpt.pt"
    torch.save(
        {
            "arch": "m3",
            "tier": "legacy_m3",
            "model_cfg": legacy_dict,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    reloaded, _ = load_checkpoint_model(ckpt_path, device="cpu")
    assert isinstance(reloaded, RecursiveSLM)
    assert reloaded.cfg.use_gated_attention is False
    assert reloaded.cfg.use_canon_layers is False
    assert reloaded.cfg.use_loop_attn_res is False
    assert reloaded.g_beta is not None

    ids = torch.randint(0, tok.vocab_size, (1, 12))
    with torch.no_grad():
        ref, _, _ = model.forward_logits(ids, num_loops=4)
        got, _, _ = reloaded.forward_logits(ids, num_loops=4)
        assert torch.allclose(ref, got, atol=1e-6)


def test_torch_backend_cached_scoring_and_generate_parity_with_tier1_and_memory() -> None:
    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_tier1_eval",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=2,
        lora_rank=4,
        head_dim=16,
        vocab_size=tok.vocab_size,
        max_seq_len=256,
        mem_key_dim=16,
        use_episodic_memory=True,
        use_null_mem_bias=True,
        use_reg_jepa=True,
        rope_fraction=0.75,
        relational_kv_heads=1,
        relational_num_symbols=8,
        use_context_gated_lora=True,
        use_gated_attention=True,
        use_canon_layers=True,
        canon_kernel_size=4,
        use_loop_attn_res=True,
        loop_attn_res_window=4,
    )
    model = RecursiveSLM(cfg).eval()
    with torch.no_grad():
        assert model.w_depth_q is not None
        model.w_depth_q.normal_(0.0, 0.25)

    store = TokenIdEpisodicStore(max_episodes=64, key_dim=16)
    store.ingest_texts(["bear is bigger than wolf .", "wolf is bigger than fox ."], tok)
    model.refresh_store_dense_keys(store, device="cpu", pad_id=tok.pad_id)

    backend = TorchSlmEvalBackend(
        model,
        tok,
        device="cpu",
        eval_loops=6,
        use_prefix_lm=True,
        use_amp_bf16=False,
        episodic_store=store,
    )
    prompt = "TASK: MUTUAL ENTAILMENT\nSAMPLE: wolf\nARRAY:\n1. bear\n2. dog\nANSWER:"
    continuations = (" bear\n", " dog\n", " fox\n")
    cached_scores = backend.score_continuations(prompt, continuations)

    prompt_ids = tok.encode(prompt)
    enc_mem = backend._encode_prompt_episodic_memory(prompt_ids, prompt_text=prompt)
    p_len = len(prompt_ids)
    prefix = [*prompt_ids, *tok.reg_ids]
    uncached_scores: list[float] = []
    with torch.no_grad():
        for cont in continuations:
            full_no_reg = tok.encode(prompt + cont)
            cont_ids = full_no_reg[p_len:]
            seq = [*prefix, *cont_ids]
            inp = torch.tensor([seq[:-1]], dtype=torch.long)
            allow = torch.from_numpy(build_prefix_lm_allow_mask(len(seq) - 1, p_len))
            logits, _, _ = model.forward_logits(inp, num_loops=6, attention_allow_mask=allow, encoded_mem=enc_mem)
            log_probs = F.log_softmax(logits[0].float(), dim=-1)
            start = len(prefix) - 1
            uncached_scores.append(sum(float(log_probs[start + i, tid].item()) for i, tid in enumerate(cont_ids)))

    for c_s, u_s in zip(cached_scores, uncached_scores, strict=True):
        assert c_s == pytest.approx(u_s, abs=1e-4)

    gen = backend.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert isinstance(gen, str)


def test_full_checkpoint_eval_smoke_with_capped_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("entailment_lab")
    from dataclasses import replace

    from entailment_lab import entailment, lrffc, reading, vpmts

    import dev_slm.eval.full_eval as full_eval_mod

    tok = DevelopmentalTokenizer.train(_MINI_CORPUS, vocab_size=512, min_frequency=2)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = RecursiveSlmConfig(
        tier="tiny_full_eval",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tok.vocab_size,
        max_seq_len=512,
        use_episodic_memory=False,
    )
    model = RecursiveSLM(cfg).eval()
    ckpt_path = tmp_path / "checkpoint_final.pt"
    torch.save(
        {"arch": "m1", "tier": "tiny", "model_cfg": asdict(cfg), "model_state_dict": model.state_dict()},
        ckpt_path,
    )

    # Trim teach_episodes & use shallow R=2 loops so full_eval smoke test completes in a few seconds on CPU.
    orig_vp = vpmts.build_vpmts_suite
    orig_lr = lrffc.build_lrffc_suite
    orig_rd = reading.build_reading_suite
    orig_en = entailment.build_entailment_suite
    monkeypatch.setattr(
        vpmts,
        "build_vpmts_suite",
        lambda **kw: replace(
            s := orig_vp(**kw),
            teach_identical_episodes=s.teach_identical_episodes[:2],
            teach_non_identical_episodes=s.teach_non_identical_episodes[:2],
        ),
    )
    monkeypatch.setattr(
        lrffc,
        "build_lrffc_suite",
        lambda **kw: replace(s := orig_lr(**kw), teach_episodes=s.teach_episodes[:2]),
    )
    monkeypatch.setattr(
        reading,
        "build_reading_suite",
        lambda **kw: replace(s := orig_rd(**kw), teach_episodes=s.teach_episodes[:2]),
    )
    monkeypatch.setattr(
        entailment,
        "build_entailment_suite",
        lambda **kw: replace(s := orig_en(**kw), teach_episodes=s.teach_episodes[:4]),
    )

    out_path = tmp_path / "eval_full.json"
    payload = full_eval_mod.run_full_checkpoint_eval(
        ckpt_path,
        tok_path,
        out_path=out_path,
        device="cpu",
        quick=True,
        max_items_per_rung=1,
        num_shots=2,
        teach_steps=1,
        teach_eval_loops=2,
        eval_depths=(("R2", 2, False),),
    )
    assert out_path.exists()
    assert set(payload["zero_adapt"].keys()) == {"R2"}
    assert set(payload["teach_lora"].keys()) == {"vpmts", "reading", "lrffc", "entailment"}
