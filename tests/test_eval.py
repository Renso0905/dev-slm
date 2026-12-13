"""Tests for Mode B/A prompt builders, balanced sorting, 48-chain isolation, and live dry-run eval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from dev_slm.eval import (
    DeterministicDryRunBackend,
    balanced_kmeans_partition,
    build_mode_a_diagnostic_cloze,
    compute_isolated_entailment_metrics,
    format_choice_continuations,
    retrieve_entailment_premises,
    run_five_pillar_eval,
    select_entailment_shots,
)


@dataclass(frozen=True)
class _FakeEdge:
    sample: str
    relation: str
    target: str
    chain_id: str

    def to_sentence(self) -> str:
        return f"{self.sample} {self.relation} {self.target} ."


@dataclass(frozen=True)
class _FakeEntailmentEp:
    chain_id: str
    item_id: str
    entailment_kind: str
    frame: str
    sample_word: str
    relation: str
    target_word: str
    choices: tuple[str, ...]
    prompt: str


def test_format_choice_continuations_uses_prefix_free_boundary() -> None:
    conts = format_choice_continuations(("frog", "froglet", ">>"), boundary="\n")
    assert conts == (" frog\n", " froglet\n", " >>\n")


def test_select_entailment_shots_excludes_held_out_chains_and_matches_kind() -> None:
    met_ids = frozenset({"size_mammal", "opp_size"})
    teach = [
        _FakeEntailmentEp("size_predator", "held_1", "mutual", "comparative", "bear", "BIGGER_THAN", "wolf", (), "P1"),
        _FakeEntailmentEp(
            "size_mammal", "met_1", "mutual", "comparative", "elephant", "SMALLER_THAN", "whale", (), "P2"
        ),
        _FakeEntailmentEp("opp_size", "met_2", "combinatorial", "opposition", "big", "SAME_AS", "large", (), "P3"),
    ]
    target = _FakeEntailmentEp(
        "opp_mood", "eval_1", "combinatorial", "opposition", "happy", "SAME_AS", "glad", ("sad", "glad"), "EVAL"
    )
    shots = select_entailment_shots(target, teach, met_ids, k=2)
    assert shots == [("P3", "large"), ("P2", "whale")]
    assert all(p != "P1" for p, _ in shots)


def test_blind_multihop_premise_retrieval_reaches_3hop_without_chain_id() -> None:
    edges = (
        _FakeEdge("park", "contains", "grove", "c_a"),
        _FakeEdge("grove", "contains", "tree", "c_b"),  # intentionally mismatched chain_id to prove blindness
        _FakeEdge("tree", "contains", "leaf", "c_c"),
        _FakeEdge("bus", "bigger", "van", "c_d"),
    )
    ep = _FakeEntailmentEp("hier_grove", "x", "combinatorial", "hierarchical", "park", "CONTAINS", "leaf", (), "P")
    sents = retrieve_entailment_premises(ep, edges, mode="blind_multihop", max_hops=3)
    assert sents == [
        "park contains grove .",
        "grove contains tree .",
        "tree contains leaf .",
    ]


def test_balanced_kmeans_partition_always_returns_exact_equal_disjoint_groups() -> None:
    words = [f"w{i}" for i in range(25)]
    # 5 tight clusters of 5 vectors each
    rng = np.random.default_rng(0)
    centers = np.eye(5, dtype=np.float32)
    embs = np.vstack([centers[i // 5] + 0.05 * rng.standard_normal(5).astype(np.float32) for i in range(25)])
    groups = balanced_kmeans_partition(words, embs, num_groups=5, items_per_group=5, seed=42)
    assert len(groups) == 5
    assert all(len(g) == 5 for g in groups)
    assert set().union(*groups) == set(words)
    # Exact cluster recovery on separable clusters.
    expected = {frozenset(words[5 * c : 5 * (c + 1)]) for c in range(5)}
    assert set(groups) == expected


def test_isolated_48_chain_metrics_excludes_5_cross_suite_chains() -> None:
    outcomes = [
        {"rung": "level_3_combinatorial", "chain_id": "hier_bakery", "correct": 1},
        {"rung": "level_3_combinatorial", "chain_id": "hier_grove", "correct": 1},
        {"rung": "level_3_combinatorial", "chain_id": "size_predator", "correct": 0},
    ]
    metrics = compute_isolated_entailment_metrics(outcomes)
    assert metrics["official_53_chains"]["trials"] == 3
    assert metrics["official_53_chains"]["correct"] == 2
    assert metrics["strictly_isolated_48_chains"]["trials"] == 2
    assert metrics["strictly_isolated_48_chains"]["correct"] == 1
    assert metrics["strictly_isolated_48_chains"]["trial_accuracy"] == pytest.approx(0.5)


def test_mode_a_diagnostic_cloze_is_explicitly_marked_non_official() -> None:
    ep = _FakeEntailmentEp(
        "size_predator", "e1", "mutual", "comparative", "wolf", "SMALLER_THAN", "bear", ("bear", "fox"), "P"
    )
    probe = build_mode_a_diagnostic_cloze(ep)
    assert probe["non_official_diagnostic_only"] is True
    assert probe["prompt"] == "wolf is smaller than"


def test_live_entailment_lab_dry_run_scorecard(tmp_path: Path) -> None:
    pytest.importorskip("entailment_lab")
    backend = DeterministicDryRunBackend(dim=16)
    out_file = tmp_path / "dry_run_scorecard.json"
    card = run_five_pillar_eval(
        backend,
        agent_name="dry_run_hash_stub",
        seed=42,
        quick=True,
        max_items_per_rung=2,
        include_premises=False,
        out_path=out_file,
    )
    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "dev-slm-scorecard-v1.2"
    mastery = loaded["pillars"]["3_benchmark_mastery"]
    assert set(mastery.keys()) == {"vpmts", "vpmts_sorting", "lrffc", "intraverbal", "reading", "entailment"}
    assert "strictly_isolated_48_chains" in mastery["entailment"]["isolation_breakdown"]
    assert set(mastery["vpmts_sorting"].keys()) == {"static_e", "contextual_in_prompt", "generative"}
    assert card["eval_protocol"]["premise_mode"] == "none_frozen_store_only"
