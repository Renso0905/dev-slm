"""Development fixtures only. Never generate the sealed books in CI."""

import json
from dataclasses import asdict, replace

import pytest
import torch

from dev_slm.data.worlds import LEVELS, WorldGenerator, training_stream
from dev_slm.eval.generalization import audit, evaluate, parse_action, protocol, reserve, trial
from dev_slm.eval.library_reader import LibraryReader
from dev_slm.eval.transfer_metrics import summarize
from dev_slm.eval.world_probes import DOSES, UNKNOWN, acquisition, functions, primary, probes
from dev_slm.memory.library import MemoryManager
from dev_slm.model.initialize import TIER
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.trainer import build_model_from_tier


@pytest.fixture(scope="module")
def tok():
    text = [e.prefix + e.continuation for e in training_stream(71, 26)]
    return DevelopmentalTokenizer.train(text * 8, vocab_size=768)


def test_generators_and_partitions(tok):
    gen = WorldGenerator(71)
    replay = list(training_stream(71, 52))
    assert replay == list(training_stream(71, 52))
    assert replay != list(training_stream(72, 52))
    assert {r.level for r in replay} == set(LEVELS)
    assert len({e.book.scope.world for e in replay}) == 52
    with pytest.raises(ValueError):
        gen.experience(0, 1)
    for i, row in enumerate(replay):
        assert set(json.loads(row.to_json())) == {"level", "book", "prefix", "continuation"}
        assert row.book.scope.split == "train"
        assert set(gen.names(0, i, 6)).isdisjoint(WorldGenerator(71, "train").names(0, i, 6))
        batch, memory = row.as_batch(tok)
        boundary = batch.prefix_len + 3
        labels = batch.ntp_labels[0]
        assert (labels[:boundary] == -100).all()
        assert labels[boundary:].tolist() == tok.encode(row.continuation, add_eos=True)
        for n, head in enumerate(batch.mtp_labels[0], 1):
            assert (head[:boundary] == -100).all() and (head[-n:] == -100).all()
            assert head[boundary:-n].tolist() == labels[boundary + n :].tolist()
        assert not batch.attention_allow_mask[: batch.prefix_len, batch.prefix_len :].any()
        if row.book.records:
            assert memory is not None and memory.chunk_tok_valid.sum() <= 96
        else:
            assert memory is None
    with pytest.raises(ValueError, match="Continuation"):
        replace(replay[1], continuation=replay[1].book.records[0].text)


def test_primary_interventions_and_fresh_names():
    g = WorldGenerator(171)
    for domain in range(4):
        sides = []
        for sample in range(16):
            w = g.world(domain, sample)
            base, bind, goal, order = primary(w)
            # Independent lookup from the public development sentences.
            for p in (base, bind, goal, order):
                rows = p.request.book.records
                manual = next(r for r in rows if r.namespace == "manual" and r.text.split()[-1][:-1] in p.request.query)
                trait = manual.text.split()[2]
                fact = next(r for r in rows if r.namespace == "facts" and r.text.endswith(" " + trait + "."))
                label = fact.text.split()[1]
                scene = next(r for r in rows if r.namespace == "scene" and r.text.split()[3] == label)
                assert scene.text.split()[0] == p.expected
                assert p.supports == (frozenset({manual.uid, fact.uid, scene.uid}),)
                assert set(asdict(p.request)) == {"book", "query", "context"}
            assert base.expected == order.expected != bind.expected == goal.expected
            assert base.request.query == bind.request.query == order.request.query
            assert base.request.book == goal.request.book
            assert set(base.request.book.records) == set(order.request.book.records)
            assert base.request.book.records != order.request.book.records
            sides.append(w.names.index(base.expected))
        assert sum(sides) == 8


def test_function_and_nested_demonstrations():
    g = WorldGenerator(123)
    p = {x.variant: x for x in functions(g, 0, 0)}
    assert p["direct"].expected == p["paired"].expected == p["irrelevant"].expected
    assert p["reverse"].expected != p["paired"].expected
    assert p["revalue_pair"].expected == p["reverse"].expected == p["new_goal"].expected
    assert p["revalue_reverse"].expected == p["paired"].expected
    assert p["unrelated"].expected == UNKNOWN
    forward = list(acquisition(g, 0, 0))[::2]
    assert [len(x.request.context.splitlines()) for x in forward] == list(DOSES)
    assert len({x.request.query for x in forward}) == 1
    assert all(b.request.context.startswith(a.request.context) for a, b in zip(forward, forward[1:]))
    assert not any(x.request.book.records for x in forward)


def test_strict_answer_parser():
    opts = ("den", "jax")
    assert parse_action(" Insert the Jax.\nnew question", opts) == "jax"
    assert parse_action("not enough information", opts) == UNKNOWN
    for text in ("", "den or jax", "garden", "jax den", "I prefer jax", "maybe"):
        assert parse_action(text, opts) is None


def test_frozen_reader_real_model_and_scoped_origins(tok):
    with torch.random.fork_rng(devices=[]):
        model = build_model_from_tier("m3", TIER).requires_grad_(False)
    reader = LibraryReader(model, tok, loops=4)
    g = WorldGenerator(211)
    case = next(primary(g.world(0, 0)))
    w = case.request.book
    state = [p._version for p in model.parameters()]
    with MemoryManager(tok) as m:
        m.publish(w.scope, w.records)
        read = m.read(w.scope, case.request.query)
        batch = m.pack(read)
        enc = model.encode_episodic_memory(batch)
        assert enc.sources.ids[enc.sources.valid].numel() > 0
        offsets = enc.sources.origins[0, :, 1]
        assert not enc.sources.pairs[0, :-1, 0][offsets[:-1] != offsets[1:]].any()
        output, _ = reader.respond(case.request.prompt, m, read, max_ids=2)
        assert isinstance(output, str)
        assert len(reader.rank(case.request.prompt, m, read, case.options)) == 2
        assert reader._selection is None
        with pytest.raises(RuntimeError):
            reader.generate("unused")
    assert state == [p._version for p in model.parameters()]
    assert not model.training


class BlindReader:
    """Answers never depend on the solver. Forced choice must happen after generation."""

    def __init__(self, tok):
        self.tokenizer = tok
        self.events = []

    def respond(self, prompt, manager, read):
        assert isinstance(prompt, str) and read.tokens <= 96
        self.events.append("free")
        return "unknown", []

    def rank(self, prompt, manager, read, options):
        assert self.events[-1] == "free"
        self.events.append("rank")
        return [0.0] * len(options)


def test_full_battery_abstention_and_paired_statistics(tok, tmp_path):
    trace = tmp_path / "dev.jsonl"
    reader = BlindReader(tok)
    report = evaluate(reader, WorldGenerator(42), 1, 4, True, True, trace)
    assert report["worlds"] == 4 and report["decisions"] == 16
    assert report["macro_complete"] == 0 and report["uncertainty"]["coverage"]["rate"] == 0
    assert report["uncertainty"]["appropriate_abstention"]["rate"] == 1
    assert report["transfer_given_direct"] == {"n": 0, "rate": None}
    assert all(curve["sustained_80"] == "over 16" for curve in report["acquisition"].values())
    assert not report["development_criteria"]["adequate_world_count"]
    rows = [json.loads(line) for line in trace.read_text(encoding="utf8").splitlines()]
    assert len(rows) == report["cost"]["trials"] == 4 * len(list(probes(WorldGenerator(42), 0, 0)))
    assert all(r["rank_correct"] in (None, False) for r in rows)
    for row in rows:
        row["correct"] = True
        row["action"] = row["expected"]
    full = summarize(rows, draws=100)
    assert full["macro_complete"] == 1 and full["complete_ci95"] == [1.0, 1.0]
    assert full["transfer_given_direct"]["rate"] == 1
    assert all(curve["sustained_80"] == 1 for curve in full["acquisition"].values())
    rows[0]["correct"] = False
    assert summarize(rows, draws=100)["macro_complete"] == 0.75
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + [rows[0]])


def test_audit_and_no_direct_path_from_options(tok):
    audit_result = audit(tok, 1701, 2)
    assert audit_result["worlds"] == 8 and not audit_result["shortcut_alarm"]
    p = next(primary(WorldGenerator(21).world(0, 0)))
    r = BlindReader(tok)
    row, log = trial(r, replace(p, options=("secret", *p.options)), calls=1, rank=True)
    assert r.events == ["free", "rank"]
    assert row["search_calls"] == 1 and "secret" not in str(log["queries"])


def test_plan_guard_does_not_generate_confirmation(tmp_path):
    plan = tmp_path / "fixture.json"
    plan.write_text(json.dumps(protocol()), encoding="utf8")
    with pytest.raises(ValueError, match="completed"):
        reserve(plan, "test", {"total_tokens_seen": 0})
    assert not plan.with_suffix(".json.used").exists()
    # A synthetic completion tests the lock alone, never the generator.
    summary = {"status": "completed", "total_tokens_seen": 1}
    reserve(plan, "test", summary)
    with pytest.raises(FileExistsError):
        reserve(plan, "test", summary)
    plan.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="changed"):
        reserve(plan, "test", summary)
