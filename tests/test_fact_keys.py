"""Controlled fact-key comparisons must hold evidence, packing, and candidate scoring fixed."""

import numpy as np
import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval.fact_keys import margins, pack, summarize, trials
from dev_slm.eval.m10_diagnostics import score_prompt_choices
from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

WORDS = ("otter", "falcon", "badger", "meadow", "velvet", "beaver")


@pytest.mark.parametrize("task", ["one", "one_joint", "two", "balanced", "time", "cube_time", "cube_opp"])
def test_world_balance_and_counterfactuals(task):
    rows = list(trials(task, WORDS, False))
    assert [row.target for row in rows] == ([0, 1, 1, 0] if task.startswith("cube") else [0, 1, 0, 1])
    for r, rr in zip(rows, trials(task, WORDS, True), strict=True):
        assert r.facts == rr.facts[::-1]
        assert (r.choices, r.prompt, r.target) == (rr.choices, rr.prompt, rr.target)
    if task.startswith("cube"):
        assert len({r.facts for r in rows}) == 4
        assert len({(r.prompt, r.choices) for r in rows}) == 1
    else:
        for a, b in (rows[:2], rows[2:]):
            assert a.facts == b.facts and a.prompt != b.prompt and a.choices == b.choices
        assert rows[0].choices == rows[2].choices[::-1]


def test_fact_key_summary_resamples_worlds_and_rejects_nonfinite():
    signed = np.ones((2, 2, 4))
    signed[0, 1, 0] = 0.0
    rate = summarize(signed, False)
    assert rate["group"] == dict(pairs=3, all_four=1, ties=1)
    assert rate["paired_change"]["mean"] == 0.25
    assert rate["paired_change"]["n"] == 2
    assert summarize(signed, True)["paired_change"]["mean"] == 0.5
    signed[0, 1, 0] = np.nan
    with pytest.raises(ValueError):
        summarize(signed, False)


def test_batched_group_scores_match_eager_backend_and_fact_spans():
    rows = list(trials("balanced", WORDS, False))[::2]
    corpus = [" ".join(WORDS), *rows[0].facts, rows[0].prompt, *[f"Answer: {w}\n" for w in WORDS]]
    tok = DevelopmentalTokenizer.train(corpus * 12, vocab_size=512, min_frequency=2)
    memory, ids = pack(rows, tok, False)
    assert torch.equal(ids >= 0, memory.chunk_tok_valid)
    for i, row in enumerate(rows):
        actual = memory.unique_ep_ids.flatten()[memory.chunk_tok_flat_idx[i, 0]]
        for eid, fact in enumerate(row.facts):
            assert actual[ids[i, 0] == eid].tolist() == tok.encode(fact)
    torch.manual_seed(21)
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
        use_episodic_memory=True,
    )
    model = RecursiveSLM(cfg).eval()
    backend = TorchSlmEvalBackend(model, tok, device="cpu", eval_loops=8, use_cuda_graph=False, bind_evidence=True)
    with torch.no_grad():
        grouped, per_fact = margins(model, tok, rows, False, torch.device("cpu"))
        for i, row in enumerate(rows):
            result = score_prompt_choices(backend, row.prompt, row.choices, facts=row.facts, record_loops=())
            a, b = result["full_scores"]
            assert grouped[i] == pytest.approx(a - b, abs=1e-4)
        assert np.isfinite(per_fact).all()
        assert not np.allclose(grouped, per_fact)
