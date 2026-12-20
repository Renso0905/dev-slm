"""Leakage, causality, routing and measurement contracts for the two frozen architectures."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dev_slm.memory.library import MemoryManager, Record
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import supplied_replication as replication
from dev_slm_liquid.supplied import (
    COLORS,
    ITEMS,
    PEOPLE,
    example,
    fresh,
    inputs,
    loss,
    mask,
    target,
    train,
    training_batch,
)
from dev_slm_liquid.supplied_eval import NEW_ITEMS, cases, generate, matched, restore, score


@pytest.fixture(scope="module")
def tok():
    lines = [f"The {w} has the {w}. The color for the {w} is {w}.\n" for w in (*COLORS, *PEOPLE, *ITEMS, *NEW_ITEMS)]
    return DevelopmentalTokenizer.train(lines * 16, vocab_size=768, min_frequency=2)


def test_disjoint_worlds_and_edits():
    for i in range(80):
        for split in ("train", "development"):
            e = example(i, "compose", split)
            colors = [r.split()[-1][:-1] for r in e.records if " is " in r]
            assert len(set(colors)) == 3
            assert (len({COLORS.index(c) % 2 for c in colors}) == 1) == (split == "development")
            assert not any(e.prompt in r for r in e.records)
            for edit in ("binding", "property", "question", "reorder", "irrelevant", "other_owner", "other_item"):
                alt = example(i, "compose", split, edit)
                assert e.scope == alt.scope
                assert (alt.prompt == e.prompt) == (edit != "question")
                assert (alt.answer != e.answer) == (edit in ("binding", "property", "question"))
                if edit in ("binding", "property", "irrelevant", "reorder"):
                    assert Counter(" ".join(e.records).split()) == Counter(" ".join(alt.records).split())
                if edit == "question":
                    assert alt.records == e.records
            for edit in ("missing_owner", "missing_item"):
                unknown = example(i, "compose", split, edit)
                assert unknown.answer == "?" and len(unknown.records) == 6
                assert any(e.answer in r for r in unknown.records)


def test_planner():
    assert training_batch(1, 8, 100) == training_batch(1, 8, 100)
    assert [e.answer for e in training_batch(20, 24, 100)].count("?") == 3
    with pytest.raises(ValueError):
        training_batch(1, 6, 10)
    with pytest.raises(ValueError):
        fresh("A")
    with pytest.raises(ValueError, match="Unmatched"):
        matched({"U": {"steps": 1}, "D": {"steps": 2}})


def test_supplied_fork_b_matches_catalog_and_excludes_labels(tok):
    examples = cases("base", 3)
    x, pool, rows = inputs(tok, examples, "cpu")
    for i, e in enumerate(examples):
        with MemoryManager(tok) as manager:
            pages = [Record("test", str(j), "episodic", s, "page") for j, s in enumerate(e.records)]
            manager.publish(e.scope, pages)
            read = manager.supplied(e.scope, [p.uid for p in pages])
            assert not read.searches
            packed = manager.pack(read)
            assert torch.equal(
                pool.unique_ep_ids.flatten()[pool.chunk_tok_flat_idx[i]][pool.chunk_tok_valid[i]],
                packed.unique_ep_ids.flatten()[packed.chunk_tok_flat_idx][packed.chunk_tok_valid],
            )
        assert x[i].tolist() == [*tok.encode(e.prompt), *tok.reg_ids]
        assert rows[i].events[0].end == len(tok.encode(e.prompt))
    y, other, plans = inputs(tok, [replace(e, answer="?") for e in examples], "cpu")
    assert torch.equal(x, y) and rows == plans
    assert torch.equal(pool.unique_ep_ids, other.unique_ep_ids)
    assert torch.equal(pool.chunk_tok_flat_idx, other.chunk_tok_flat_idx)
    with pytest.raises(ValueError, match="six complete"):
        inputs(tok, [replace(examples[0], records=examples[0].records[:-1])], "cpu")


@pytest.mark.parametrize("arm", ["U", "D"])
def test_joint_next_token_loss(tok, arm):
    model = fresh(arm).train()
    assert model.counts()["inference_total"] == (1968936 if arm == "U" else 1993864)
    with pytest.raises(ValueError, match="read-only"):
        loss(model, tok, cases("base", 1))
    with pytest.raises(ValueError, match="frozen"):
        generate(model, tok, cases("base", 1))
    batch = [example(i, "compose") for i in range(2)]
    value, positions, source = loss(model, tok, batch)
    assert value.isfinite() and source > positions
    value.backward()
    wires = [model.pointer.router, model.w_q_mem]
    if arm == "D":
        wires += [model.cell.O_rel, model.cell.O_mem]
    assert all(w.weight.grad.isfinite().all() and w.weight.grad.norm() > 0 for w in wires)


@torch.no_grad()
def test_prefix_cache_parity_and_answer_isolation(tok):
    model = fresh("D")
    model.cell.O_mem.weight.normal_(std=0.1)
    model.cell.O_rel.weight.normal_(std=0.1)
    x, pool, rows = inputs(tok, cases("base", 2), "cpu")
    prefix = rows[0].prefix
    kwargs = dict(num_loops=4, rows=rows, mem_batch=pool, mem_query_len=prefix)
    h, _, _ = model.forward_hidden(x, attention_allow_mask=mask(x.size(1), prefix, "cpu"), **kwargs)
    teacher = torch.cat([x, torch.tensor([[target(tok, s)[0]] for s in ("red", "green")])], 1)
    full, _, _ = model.forward_hidden(teacher, attention_allow_mask=mask(teacher.size(1), prefix, "cpu"), **kwargs)
    torch.testing.assert_close(h, full[:, :-1], rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_frozen_cuda_scoring(tok):
    model = fresh("D").cuda()
    metrics = score(model, tok, 2)
    assert {"no_evidence", "no_liquid", "paired", "complete"} <= metrics.keys()
    e = cases("base", 1)[0]
    assert generate(model, tok, [e]) == generate(model, tok, [replace(e, answer="?")])


def test_novel_intermediate_terms_preserve_relation():
    for base, new in zip(cases("base", 12), cases("new_items", 12)):
        assert base.prompt == new.prompt and base.answer == new.answer
        assert set(base.records).isdisjoint(new.records)
        owner = base.prompt.split()[-2]
        item = next(r.split()[-1][:-1] for r in new.records if r.startswith(f"The {owner} has"))
        assert f"The {item} is {base.answer}." in new.records

    for first, second, composed in zip(
        cases("new_owner_lookup", 12), cases("new_color_lookup", 12), cases("new_items", 12)
    ):
        assert first.records == second.records == composed.records
        assert first.answer in NEW_ITEMS and second.prompt == f"The {first.answer} is"
        assert second.answer == composed.answer


def test_followup_uses_generated_item_even_when_wrong(monkeypatch, tok):
    from dev_slm_liquid import supplied_eval

    world = cases("base", 1)[0]
    wrong = example(0, "owner", "development", "binding").answer
    prompts = []

    def emit(model, tok, rows):
        assert rows[0].records == world.records
        prompts.append(rows[0].prompt)
        return [target(tok, wrong)[0]]

    monkeypatch.setattr(supplied_eval, "generate", emit)
    result = supplied_eval.two_pass(None, tok, 1, "base")
    assert prompts[1] == f"The {wrong} is"
    assert result == dict(valid_bridge=1, correct_bridge=0, correct=0)


def test_shared_seed_changes_initialization_only():
    old, new = (replication.initialization(s) for s in (1701, 1702))
    assert old["shared_tensors"] == new["shared_tensors"] == 112
    assert old["shared_fingerprint"] != new["shared_fingerprint"]
    assert fresh("U").seed == 1701
    reference = json.loads(Path("reports/supplied_phase1.json").read_text(encoding="utf-8"))["training"]
    pair = {k: dict(v, seed=1702) for k, v in reference.items()}
    replication.check_pair(pair, 1702, reference)
    with pytest.raises(ValueError, match="seed"):
        replication.check_pair(pair, 1701, reference)
    for row in pair.values():
        row["stream"] = "different-but-matched"
    with pytest.raises(ValueError, match="stream"):
        replication.check_pair(pair, 1702, reference)


def test_scorecard_requires_distinct_complete_seed_set():
    ref = json.loads(Path("reports/supplied_phase1.json").read_text(encoding="utf-8"))
    pairs = {s: {"shared_fingerprint": str(s)} for s in replication.SEEDS}
    assert tuple(replication.scorecard(pairs, ref)["pairs"]) == replication.SEEDS
    pairs[1702] = pairs[1701]
    with pytest.raises(ValueError, match="Repeated"):
        replication.scorecard(pairs, ref)
    del pairs[1702]
    with pytest.raises(ValueError, match="Incomplete"):
        replication.scorecard(pairs, ref)


def test_cpu_training_restores_seed_and_preserves_stream(tmp_path, tok):
    stats = []
    for seed in (1701, 1702):
        folder = tmp_path / str(seed)
        folder.mkdir()
        options = {} if seed == 1701 else {"init_seed": seed}
        train(tok, "U", "cpu", 1, 8, folder / "U.pt", **options)
        model, row = restore(folder, "U", "cpu")
        assert model.seed == row["seed"] == seed
        stats.append(row)
    assert stats[0]["fingerprint"] != stats[1]["fingerprint"]
    for key in replication.BUDGET:
        assert stats[0][key] == stats[1][key]


@pytest.mark.gpu
def test_seeded_training_round_trip(tmp_path, tok):
    stats = {}
    for seed in (1701, 1702):
        folder = tmp_path / str(seed)
        folder.mkdir()
        stats[seed] = {}
        for arm in ("U", "D"):
            train(tok, arm, "cuda", 1, 8, folder / f"{arm}.pt", init_seed=seed)
            model, row = restore(folder, arm, "cpu")
            assert model.seed == row["seed"] == seed
            stats[seed][arm] = row
    replication.check_pair(stats[1702], 1702, stats[1701])


def test_balanced_ownership_preserves_question_and_colors():
    for world in cases("base", 12):
        variants = list(replication.ownership_variants(world))
        assert variants[0] == world
        assert len({e.records for e in variants}) == 6
        assert sorted(Counter(e.answer for e in variants).values()) == [2, 2, 2]
        for e in variants:
            assert e.prompt == world.prompt and e.scope == world.scope
            for old, new in zip(world.records, e.records):
                assert old == new if " is " in old else old.split()[:-1] == new.split()[:-1]
            noun = next(r.split()[-1][:-1] for r in e.records if r.startswith(f"The {e.prompt.split()[-2]} has"))
            assert f"The {noun} is {e.answer}." in e.records


def test_balanced_scoring_distinguishes_invariance_from_composition(monkeypatch, tok):
    model = fresh("U")
    constant = {e.scope: target(tok, e.answer)[0] for e in cases("base", 5)}
    monkeypatch.setattr(replication, "generate", lambda m, t, batch: [constant[e.scope] for e in batch])
    assert replication.balanced(model, tok, 5) == dict(correct=10, all_six=0, constant=5)
    monkeypatch.setattr(replication, "generate", lambda m, t, batch: [target(t, e.answer)[0] for e in batch])
    assert replication.balanced(model, tok, 5) == dict(correct=30, all_six=5, constant=0)
