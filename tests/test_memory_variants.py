"""M4/M5 must keep source provenance and cannot look at the benchmark answers."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest
import torch

from dev_slm.config import RecursiveSlmConfig
from dev_slm.eval.binding_probe import worlds
from dev_slm.eval.memory_ablation import AuditAdapter, compare, summary
from dev_slm.eval.torch_backend import TorchSlmEvalBackend
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.memory.association import AssociationGraph, evidence_groups, pack_bound_evidence
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer

FACTS = ("onyx meets jade.", "jade meets amber.", "amber meets coral.", "linen follows cloud.")


def tiny_store():
    store = TokenIdEpisodicStore(key_dim=2)
    for i, s in enumerate(FACTS):
        store.add_episode(s, [10 + i, 20 + i, 30 + i])
    return store


def test_walk_connects_observations_and_abstains():
    store = tiny_store()
    graph = AssociationGraph(store)
    ids = graph.retrieve("onyx", None, budget=9)
    assert ids[0] == 0 and set(ids) == {0, 1, 2}
    assert graph.retrieve("unknown", np.array([1.0, 0.0]), budget=96) == []
    assert graph.retrieve("onyx", None, budget=2) == []
    assert graph.retrieve("onyx", None, budget=5) == [0]
    assert graph.retrieve("onyx", None, budget=99, limit=1) == [0]
    assert ids == graph.retrieve("onyx", None, budget=9)
    store.add_episode("onyx follows coral.", [1, 2, 3])
    with pytest.raises(RuntimeError, match="frozen"):
        graph.retrieve("onyx", None, budget=9)


def test_walk_uses_dense_for_ties_and_keeps_direct_anchor():
    store = TokenIdEpisodicStore(key_dim=2)
    for i, term in enumerate(("jade", "amber")):
        store.add_episode("onyx " + term, [i + 4, 2], dense_key=np.eye(2)[i])
    graph = AssociationGraph(store)
    assert graph.retrieve("onyx", np.array([0.0, 1.0]), budget=2) == [1]
    assert graph.retrieve("onyx", np.array([1.0, 0.0]), budget=2) == [0]


def test_same_predicate_in_disconnected_facts_is_not_a_binding():
    store = tiny_store()
    unrelated = store.add_episode("nickel meets bronze.", [40, 20, 41])
    assert evidence_groups(store, [0, unrelated, 1], "onyx", budget=12) == [[0, 1], [unrelated]]


def test_joint_encoding_reuses_only_original_tokens_and_respects_limits():
    store = tiny_store()
    before = [asdict(store.get(i)) for i in range(4)]
    groups = evidence_groups(store, [0, 3, 1, 2, 0], "onyx", budget=12)
    assert groups == [[0, 1, 2], [3]]
    batch = pack_bound_evidence(store, groups, chunk_size=10, k_mem=15, pad_id=2)
    assert batch is not None
    assert batch.unique_ep_ids[0].tolist() == [10, 20, 30, 11, 21, 31, 12, 22, 32]
    assert batch.chunk_tok_valid.sum().item() == 12
    assert batch.chunk_tok_ep_idx.flatten()[:12].tolist() == [0] * 9 + [1] * 3
    assert evidence_groups(store, [0, 1, 2], "onyx", budget=8, max_group_tokens=5) == [[0], [1]]
    assert evidence_groups(store, [0], "onyx", budget=2) == []
    assert pack_bound_evidence(store, [], chunk_size=10, k_mem=12, pad_id=2) is None
    assert [asdict(store.get(i)) for i in range(4)] == before


def test_fact_keys_use_one_joint_read_and_preserve_attention_values():
    torch.manual_seed(4)
    model = RecursiveSLM(
        RecursiveSlmConfig(
            tier="tiny",
            d_model=64,
            d_emb=16,
            d_ff=128,
            n_q_heads=2,
            n_kv_heads=1,
            lora_rank=4,
            head_dim=32,
            vocab_size=128,
            max_seq_len=64,
        )
    ).eval()
    batch = pack_bound_evidence(tiny_store(), [[0, 1], [2]], chunk_size=10, k_mem=12, pad_id=2)
    plain = model.encode_episodic_memory(batch)
    # Reuse local ID zero in the second episode and on padded slots.
    ids = torch.tensor([[[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]]])
    states = []
    handle = model.prelude.register_forward_hook(lambda _, args, result: states.append(result[0]))
    try:
        split = model.encode_episodic_memory(batch, fact_ids=ids)
    finally:
        handle.remove()
    assert len(states) == 1
    assert plain.k_tok_live is None
    for field in ("k_ep_live", "k_mem_entry", "v_mem_entry", "k_mem_core", "v_mem_core", "chunk_tok_valid"):
        assert torch.equal(getattr(plain, field), getattr(split, field))
    for i, (episode, start) in enumerate(((0, 0), (0, 3), (1, 0))):
        mean = states[0][episode, start : start + 3].mean(0)
        expected = torch.nn.functional.normalize(model.w_k_mem(mean), dim=0)
        torch.testing.assert_close(split.k_tok_live[0, 3 * i : 3 * i + 3], expected.expand(3, -1))
    assert torch.count_nonzero(split.k_tok_live[:, 9:]) == 0
    assert torch.equal(split.k_tok_live[0, 6:9], plain.k_ep_live[1].expand(3, -1))
    assert not torch.equal(*split.k_tok_live[0, [0, 3]])
    assert torch.equal(split.expand_batch(2).k_tok_live[1], split.k_tok_live[0])
    h = torch.randn(1, 5, 64)
    bias = model._compute_mem_bias(h, split)
    assert bias[..., 9:12].isneginf().all()
    assert torch.isfinite(bias[..., -1]).all()
    bias[..., :9].sum().backward()
    assert model.w_k_mem.weight.grad.norm() > 0
    for bad in (ids.float(), ids[:, :, :-1]):
        with pytest.raises(ValueError, match="fact IDs"):
            model.encode_episodic_memory(batch, fact_ids=bad)


def test_backend_sanitizes_graph_query_and_shares_bound_memory(monkeypatch):
    tokenizer = DevelopmentalTokenizer.train(list(FACTS) * 8, vocab_size=512, min_frequency=2)
    cfg = RecursiveSlmConfig(
        tier="tiny",
        d_model=64,
        d_emb=16,
        d_ff=128,
        n_q_heads=2,
        n_kv_heads=1,
        lora_rank=4,
        head_dim=32,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=256,
        use_episodic_memory=True,
    )
    model = RecursiveSLM(cfg).eval()
    store = TokenIdEpisodicStore(key_dim=cfg.mem_key_dim)
    for fact in FACTS:
        store.add_episode(fact, tokenizer.encode(fact))
    backend = TorchSlmEvalBackend(
        model, tokenizer, eval_loops=2, episodic_store=store, associative_retrieval=True, bind_evidence=True
    )
    queries = []
    monkeypatch.setattr(backend, "_compute_dense_query", lambda ids: queries.append(ids))

    def score(choices):
        prompt = f"SAMPLE: cloud\nANSWER: linen\n\nSAMPLE: onyx\nARRAY:\n{choices}\nANSWER:"
        scores = backend.score_continuations(prompt, (" jade\n", " linen\n"))
        assert np.isfinite(scores).all()
        return backend.last_retrieved_episodes

    selected = score("jade, linen")
    assert selected == score("cloud, coral")
    assert queries[0] == queries[1] == tokenizer.encode("SAMPLE: onyx onyx onyx")
    assert all(row["id"] != 3 for row in selected)
    assert any(len(group) > 1 for group in backend.last_evidence_groups)
    assert backend.last_loops_run == 2
    with torch.no_grad():
        assert backend._encode_prompt_episodic_memory([], prompt_text="SAMPLE: absent") is None
    assert backend.last_evidence_groups == backend.last_retrieved_episodes == []


def test_paired_summary_resamples_chains_and_rejects_unmatched_rows():
    rows = [
        dict(trial=str(i), chain_id=chain, correct=1, kind="mutual", hop=1)
        for i, chain in enumerate(["coord_ocean", "x", "x"])
    ]
    ref = [dict(r, correct=0) for r in rows]
    stats = summary(rows, ref, 42)
    assert stats["all_53"]["mutual"]["trials"] == 3
    isolated = stats["isolated_48"]["mutual"]
    assert isolated["chains"] == 1 and isolated["wins"] == 2
    assert isolated["ci95_pp"] == [100.0, 100.0]
    with pytest.raises(ValueError):
        compare(rows, ref[::-1], 42)
    with pytest.raises(ValueError):
        summary(rows, ref[:-1], 42)


@pytest.mark.parametrize("direction", ["before", "after"])
def test_control_changes_links_without_removing_candidates(direction):
    words = ["jade", "cloud", "coral", "linen", "amber", "onyx"]
    cases = list(worlds(words, [2, 1, 0, 3], direction))
    assert [y for _, y in cases] == [0, 1, 1, 0]
    for facts, target in cases:
        edges = [s.rstrip(".").split(" comes before ") for s in facts]
        follow = dict(edges) if direction == "after" else {b: a for a, b in edges}
        assert follow[follow[words[0]]] == words[-2:][target]
        assert all(" ".join(facts).count(w) == 1 for w in words[-2:])


def test_audit_never_reads_suite_premises_and_records_only_whole_sources():
    from types import SimpleNamespace

    class NoPremises:
        teach_episodes = ()
        met_warmup_chain_ids = frozenset()

        @property
        def train_premises(self):
            raise AssertionError("Stored observations only")

    backend = SimpleNamespace(
        score_continuations=lambda prompt, choices: [1.0, 0.0],
        last_retrieved_episodes=[{"id": 0}, {"id": 1}],
        mem_k_tokens=5,
        episodic_store=tiny_store(),
        last_evidence_groups=[],
    )
    episode = SimpleNamespace(
        prompt="SAMPLE: onyx\nARRAY:\njade\ncoral\nANSWER:",
        choices=("jade", "coral"),
        rung="one",
        target_index=0,
        chain_id="unseen",
        item_id="one",
        entailment_kind="mutual",
        hop_distance=1,
        frame=SimpleNamespace(value="example"),
    )
    adapter = AuditAdapter(backend, suite_name="entailment", suite=NoPremises(), include_premises=False)
    assert adapter.select_choice(episode) == 0
    row = adapter.episode_outcomes[0]
    assert row["partial"] and row["ids"] == [0] and row["tokens"] == 5
