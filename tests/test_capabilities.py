"""Tests for the 4-pillar Capabilities, Fluency & Zero-Shot Episodic Fact Editing Probe."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.data.procedural_relations import collect_entailment_lab_banned_words
from dev_slm.eval import (
    CapabilitiesConfig,
    TorchSlmEvalBackend,
    compute_fluency_metrics,
    run_capabilities_probe,
)
from dev_slm.eval.capabilities import (
    CONTROL_PROSE_PROMPTS,
    CONTROL_QA_ITEMS,
    EPISODIC_DISTRACTOR_TEXTS,
    EPISODIC_FACT_ITEMS,
    FLUENCY_PROMPTS,
    OOD_EPISODIC_DISTRACTOR_TEXTS,
    OOD_EPISODIC_FACT_ITEMS,
    OOD_READING_QA_ITEMS,
    PARAMETRIC_FACT_ITEMS,
    READING_QA_ITEMS,
    _score_greedy_reply,
)
from dev_slm.eval.capabilities import main as capabilities_main
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

_TEST_CORPUS = [
    "Once upon a time Clara opened a dusty chest and found a brass lantern.",
    "Question: What star lies at the center of our solar system? Answer: the Sun.",
    "The town of Korvale holds its lantern festival in November.",
    "Passage: Toby carried a copper flask. Question: Who carried it? Answer: Toby.",
] * 30


def test_capabilities_probe_items_pass_zero_leakage_and_disjointness() -> None:
    filt = ZeroLeakageParaphraseFilter()
    banned = collect_entailment_lab_banned_words()
    chain_words = {
        w.lower()
        for ch in HELD_OUT_CHAIN_SPECS
        for node in ch.nodes
        for w in re.findall(r"[A-Za-z]+", node)
    }
    allowed_fn_words = {"a", "the", "in", "on", "at", "under", "by", "and"}

    assert len(FLUENCY_PROMPTS) >= 15
    assert len(READING_QA_ITEMS) >= 20
    assert len(PARAMETRIC_FACT_ITEMS) >= 20
    assert len(EPISODIC_FACT_ITEMS) == 20
    assert len(CONTROL_QA_ITEMS) + len(CONTROL_PROSE_PROMPTS) == 10

    for fp in (*FLUENCY_PROMPTS, *CONTROL_PROSE_PROMPTS):
        assert filt.is_safe_document(fp.prompt)
    for d in EPISODIC_DISTRACTOR_TEXTS:
        assert filt.is_safe_document(d)

    for item in READING_QA_ITEMS:
        assert filt.is_safe_document(item.prompt)
        assert item.choices[item.target_index] == item.answer
        assert len(set(item.choices)) == len(item.choices)
        ans_ch_words = {
            w.lower()
            for txt in (item.answer, *item.choices)
            for w in re.findall(r"[A-Za-z]+", txt)
        } - allowed_fn_words
        assert not (ans_ch_words & banned), f"{item.item_id} overlaps banned words: {ans_ch_words & banned}"
        assert not (ans_ch_words & chain_words), f"{item.item_id} overlaps chain words: {ans_ch_words & chain_words}"

    for item in PARAMETRIC_FACT_ITEMS:
        assert filt.is_safe_document(item.prompt)
        assert item.choices[item.target_index] == item.answer

    for item in EPISODIC_FACT_ITEMS:
        assert filt.is_safe_document(item.fact_text)
        assert filt.is_safe_document(item.prompt)
        assert item.choices[item.target_index] == item.answer
        ans_ch_words = {
            w.lower()
            for txt in (item.answer, *item.choices)
            for w in re.findall(r"[A-Za-z]+", txt)
        } - allowed_fn_words
        assert not (ans_ch_words & banned), f"{item.item_id} overlaps banned words: {ans_ch_words & banned}"
        assert not (ans_ch_words & chain_words), f"{item.item_id} overlaps chain words: {ans_ch_words & chain_words}"


def test_ood_capabilities_splits_strictly_disjoint_from_stage2_generators_and_benchmark() -> None:
    from dev_slm.data.procedural_qa import PlainEnglishQAConfig, PlainEnglishQAGenerator

    filt = ZeroLeakageParaphraseFilter()
    banned = collect_entailment_lab_banned_words()
    chain_words = {
        w.lower()
        for ch in HELD_OUT_CHAIN_SPECS
        for node in ch.nodes
        for w in re.findall(r"[A-Za-z]+", node)
    }
    qa_gen = PlainEnglishQAGenerator(PlainEnglishQAConfig(seed=101))
    qa_pool_words = {
        w.lower()
        for pool in (
            qa_gen.names,
            qa_gen.objects,
            qa_gen.containers,
            qa_gen.places,
            qa_gen.towns,
            qa_gen.animals,
            qa_gen.materials,
            qa_gen.colors,
            qa_gen.plants,
            qa_gen.attributes,
            qa_gen.pet_names,
        )
        for w in pool
    }
    allowed_fn_words = {"a", "an", "the", "in", "on", "at", "by", "of", "and", "near", "beside", "outside", "inside"}

    assert len(OOD_READING_QA_ITEMS) >= 10
    assert len(OOD_EPISODIC_FACT_ITEMS) >= 10
    for d in OOD_EPISODIC_DISTRACTOR_TEXTS:
        assert filt.is_safe_document(d)

    for item in (*OOD_READING_QA_ITEMS, *OOD_EPISODIC_FACT_ITEMS):
        assert filt.is_safe_document(item.prompt)
        if hasattr(item, "fact_text"):
            assert filt.is_safe_document(item.fact_text)
        assert item.choices[item.target_index] == item.answer
        assert len(set(item.choices)) == len(item.choices)
        ans_ch_words = {
            w.lower()
            for txt in (item.answer, *item.choices)
            for w in re.findall(r"[A-Za-z]+", txt)
        } - allowed_fn_words
        assert not (ans_ch_words & banned), f"{item.item_id} overlaps banned words: {ans_ch_words & banned}"
        assert not (ans_ch_words & chain_words), f"{item.item_id} overlaps chain words: {ans_ch_words & chain_words}"
        assert not (ans_ch_words & qa_pool_words), (
            f"{item.item_id} overlaps PlainEnglishQAGenerator pool: {ans_ch_words & qa_pool_words}"
        )


def test_fluency_metrics_and_greedy_qa_scoring() -> None:
    diverse = [
        "The little otter swam quietly across the calm silver creek before dusk.",
        "Warm sunlight fell upon the mossy oak trunk beside the winding forest lane.",
    ]
    repetitive = [
        "the the the the the the the the the the",
        "and then and then and then and then",
    ]
    m_div = compute_fluency_metrics(diverse)
    m_rep = compute_fluency_metrics(repetitive)
    assert m_div["distinct_2"] > m_rep["distinct_2"]
    assert m_div["distinct_3"] > m_rep["distinct_3"]
    assert m_div["rep_4gram"] < m_rep["rep_4gram"]
    assert m_div["sentence_termination_rate"] == 1.0
    assert m_rep["sentence_termination_rate"] == 0.0

    item = READING_QA_ITEMS[0]  # Toby
    assert _score_greedy_reply("Toby.", item)["exact"] == 1
    assert _score_greedy_reply("Toby carried the copper flask.", item)["substring"] == 1
    assert _score_greedy_reply("Who carried the copper flask?", item)["echo"] == 1
    assert _score_greedy_reply("Clara carried the copper flask.", item)["substring"] == 0


def test_pure_causal_generate_without_reg_tokens_matches_direct_causal_decode() -> None:
    tok = DevelopmentalTokenizer.train(_TEST_CORPUS, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny_m3_cap",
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
        use_gated_attention=True,
        use_canon_layers=True,
        use_loop_attn_res=True,
    )
    model = RecursiveSLM(cfg).eval()
    backend = TorchSlmEvalBackend(
        model, tok, device="cpu", eval_loops=4, use_amp_bf16=False, use_cuda_graph=False
    )
    prompt = "Once upon a time Clara opened"
    out_backend = backend.generate(
        prompt, max_new_tokens=6, temperature=0.0, stop_on_newline=False, append_reg=False, use_prefix_lm=False
    )

    # Compare against raw uncached causal greedy decode without any <reg_0..3> injection.
    ids = tok.encode(prompt)
    gen_ids: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            inp = torch.tensor([[*ids, *gen_ids]], dtype=torch.long)
            logits, _, _ = model.forward_logits(inp, num_loops=4, attention_allow_mask=None)
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            if nxt == tok.eos_id:
                break
            gen_ids.append(nxt)
    out_direct = tok.decode(gen_ids, skip_special_tokens=True).strip()
    assert out_backend == out_direct


def test_run_capabilities_probe_and_cli_roundtrip_without_mutating_bias(tmp_path: Path) -> None:
    tok = DevelopmentalTokenizer.train(_TEST_CORPUS, vocab_size=512, min_frequency=2)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = RecursiveSlmConfig(
        tier="tiny_cap_e2e",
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
        use_loop_attn_res=True,
    )
    model = RecursiveSLM(cfg).eval()
    with torch.no_grad():
        assert model.null_mem_bias is not None
        model.null_mem_bias.fill_(2.5)

    out_json = tmp_path / "cap.json"
    out_md = tmp_path / "cap_transcript.md"
    report = run_capabilities_probe(
        model,
        tok,
        cfg=CapabilitiesConfig(
            eval_loops=3,
            fluency_max_tokens=8,
            qa_max_tokens=4,
            use_amp_bf16=False,
            use_cuda_graph=False,
            null_mem_bias_override=-2.0,
        ),
        device="cpu",
        label="tiny_override",
        out_json=out_json,
        out_transcript=out_md,
    )
    # Override must restore original learned null_mem_bias after probing.
    assert model.null_mem_bias.item() == pytest.approx(2.5)
    assert report["learned_null_mem_bias"] == pytest.approx(2.5)
    assert report["effective_null_mem_bias"] == pytest.approx(-2.0)
    assert out_json.exists() and out_md.exists()
    assert set(report["pillars"].keys()) == {
        "1_fluency_and_speaking",
        "2_in_context_reading_qa",
        "3_parametric_factual_knowledge",
        "4_zero_shot_episodic_editing",
    }
    assert report["pillars"]["4_zero_shot_episodic_editing"]["retrieval_recall"] > 0.8
    assert "ood_generalization" in report
    assert report["ood_generalization"]["reading_qa"]["n_items"] == len(OOD_READING_QA_ITEMS)
    assert report["ood_generalization"]["episodic_editing"]["retrieval_recall"] > 0.8

    ckpt_path = tmp_path / "checkpoint_final.pt"
    torch.save(
        {
            "arch": "m3",
            "tier": "tiny_cap_e2e",
            "model_cfg": cfg.__dict__,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    cli_json = tmp_path / "cli_cap.json"
    rc = capabilities_main(
        [
            "--ckpt",
            str(ckpt_path),
            "--tokenizer",
            str(tok_path),
            "--eval-loops",
            "2",
            "--fluency-max-tokens",
            "6",
            "--qa-max-tokens",
            "4",
            "--device",
            "cpu",
            "--no-amp",
            "--no-cuda-graph",
            "--out-json",
            str(cli_json),
        ]
    )
    assert rc == 0
    cli_loaded = json.loads(cli_json.read_text(encoding="utf-8"))
    assert cli_loaded["learned_null_mem_bias"] == pytest.approx(2.5)
