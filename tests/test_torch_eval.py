"""Tests for TorchSlmEvalBackend parity (KV-cached scoring vs full pass) and live entailment-lab run."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from dev_slm.config import RecursiveSlmConfig
from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.eval import TorchSlmEvalBackend, run_five_pillar_eval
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
