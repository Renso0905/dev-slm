"""Only disposable fixtures, no pilot or reserved partition."""

import json
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
import torch

from dev_slm.data.development_stream import collate, observation
from dev_slm.data.worlds import Book, WorldGenerator
from dev_slm.eval.development_review import cases, variant
from dev_slm.memory.library import Record
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import (
    MEM,
    REVIEWS,
    SKILLS,
    Pilot,
    apply_review,
    count,
    flagged,
    initial,
    plan_update,
    restore,
    simulate,
    ticket,
)
from dev_slm.train.development_runtime import advance, prepared_update, rehearse
from dev_slm.train.readiness import controller_checks, dashboard_check, examples, source_checks
from dev_slm.train.telemetry import KEYS, commit, dashboard, fixture, rewind, start


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        ["A lamp and a wagon. The kite log was written in my book.", "b f g k d j m p"] * 20, vocab_size=768
    )


def test_plan_does_not_import_optimizer(tmp_path):
    cmd = "import sys,dev_slm.train.development; assert 'dev_slm.train.optim' not in sys.modules"
    subprocess.run([sys.executable, "-c", cmd], check=True)
    cfg = Pilot.load()
    bad = tmp_path / "changed.json"
    bad.write_text(json.dumps(dict(asdict(cfg), seed=9)))
    with pytest.raises(ValueError):
        Pilot.load(bad)
    result = simulate(tmp_path)
    assert result["sources"] == cfg.sources
    assert result["windows"] == 97664 and result["enabled"] == 52251 and result["memory"] == MEM
    assert result["positions"] == 100007936 and result["causal"] == 73248 and result["prefix"] == 24416
    assert [r["update"] for r in result["milestones"] if r["review"] is not None] == REVIEWS
    assert result["milestones"][0]["positions"] == 1015808
    assert result["milestones"][0]["phase"] == 1
    assert sum(result["buckets"].values()) == 97664 - 24416 - 9767 - 1953
    assert restore(json.loads((tmp_path / "controller.json").read_text()))["replay_left"] == 0


def test_eligible_complete_sets_and_retention():
    s = initial()
    s["skills"][0]["baselines"] = [dict(difficulty=0, score=count(864, 1024))]
    s["skills"][0]["difficulty"] = 1
    for u in (100, 200):
        s["update"] = u
        summary = dict(
            **ticket(s, str(u)),
            results={"discrimination": dict(families=64, names=[52, 64], wording=[45, 64], baseline=[944, 1024])},
            retention={"0/0": {"screen": [51, 64]}},
        )
        with pytest.raises(ValueError):
            apply_review(s, summary, "wrong")
        apply_review(s, summary, str(u))
        k = s["skills"][1]
        assert k["difficulty"] == int(u == 200)
        assert k["history"][-1]["retention_drop_pp"] == 4.6875
        before = json.dumps(s)
        with pytest.raises(ValueError):
            apply_review(s, summary, str(u))
        assert json.dumps(s) == before
    assert k["baselines"][0]["score"]["complete"] == 944
    assert controller_checks()["low"] == [0] * 13


@pytest.mark.parametrize(
    "retention,reason", [(None, "provisional"), ([78, 100], "below_threshold"), ([79, 100], "first_pass")]
)
def test_retention_boundary(retention, reason):
    s = initial()
    s["skills"][0]["baselines"] = [dict(difficulty=0, score=count(864, 1024))]
    s["update"] = 100
    if retention:
        assert flagged([84, 100], retention) == (reason == "below_threshold")
        retention = {"screen": [49, 64], "extra": [763 if reason == "below_threshold" else 764, 960]}
    summary = dict(
        **ticket(s, "x"),
        results={"discrimination": dict(families=64, names=[52, 64], wording=[45, 64])},
        retention={"0/0": retention},
    )
    apply_review(s, summary, "x")
    assert s["skills"][1]["reason"] == reason


def test_bad_feedback_and_drift():
    s = initial()
    s["update"] = 100
    for bad in (dict(families=32, names=[32, 64]), dict(expected="secret"), dict(slices={"domain/text": [0, 1]})):
        with pytest.raises(ValueError):
            apply_review(s, dict(**ticket(s, "x"), results={"symbols": bad}, retention={}), "x")
    with pytest.raises(ValueError):
        plan_update(s)
    with pytest.raises(ValueError):
        restore(dict(initial(), memory=MEM))
    with pytest.raises(PermissionError):
        advance(None, initial(), None, None, None, {}, 0, {}, authorization=None)


def test_restart_and_uncommitted_log(tmp_path):
    assert rehearse()["next_updates"] == {"47": 100, "99": 100, "304": 100, "305": 100}
    start(tmp_path, "simulation")
    s = initial()
    for _ in range(3):
        plan_update(s)
        commit(tmp_path, s, "simulation", dict(loss=0))
    rewind(tmp_path, 2)
    assert dashboard(tmp_path.parent, tmp_path.name)["update"] == 2


def test_admission_and_no_implicit_fallback(tok):
    assert source_checks(tok)["rejected"] == 13
    with pytest.raises(ValueError, match="proof"):
        observation(plan_update(initial())["windows"][0], tok)


@pytest.mark.parametrize("mode", ["causal_ntp", "prefix_lm"])
def test_real_masks_and_origin_namespace(tok, mode):
    rows = examples(tok, mode, 2)
    rows = [
        replace(
            r,
            book=Book(
                r.book.scope,
                (Record("log", "1", "episodic", "The lamp kite drum wagon had a label on the log.", "doc", offset=7),),
            ),
        )
        for r in rows
    ]
    prepared = collate(rows, tok)
    b, m = prepared.batch, prepared.memory
    assert b.input_ids.shape == (2, 1024) and b.input_ids[0, 96:100].tolist() == list(tok.reg_ids)
    assert b.ntp_labels[0, -1] == tok.eos_id and (b.mtp_labels[0, :, -1] == -100).all()
    assert (b.ntp_labels[:, 95:99] == -100).all()
    assert m is not None and m.chunk_tok_valid.sum(-1).max() <= 96
    assert len(prepared.origins) == 2
    assert m.origins[0, -1, 0].tolist() == [0, 0, 7, 1]
    assert m.origins[1, -1, 0].tolist() == [0, 1, 7, 1]
    if mode == "causal_ntp":
        assert not m.chunk_tok_valid[:, 0].any()
        assert b.attention_allow_mask is None
    else:
        assert b.attention_allow_mask[0, 95] and not b.attention_allow_mask[0, 96]
        assert (b.ntp_labels[:, :99] == -100).all()
    shorter = collate([replace(rows[0], ids=rows[0].ids[:200], allowed=False)], tok)
    assert shorter.stats["padding_warning"] and shorter.stats["valid"] == 204
    assert shorter.batch.ntp_labels[0, 203] == 1
    assert (shorter.batch.mtp_labels[0, :, 203:] == -100).all()
    assert not shorter.batch.attention_allow_mask[0, 204, 203]


def test_memory_protection(tok):
    row = examples(tok)[0]
    record = Record("note", "1", "episodic", "The kite log.", "notes")
    book = Book(row.book.scope, (record,))
    with pytest.raises(ValueError, match="self-window"):
        collate([replace(row, book=book, ids=tuple(tok.encode(record.text)) + row.ids[:400])], tok)
    with pytest.raises(ValueError, match="Foreign"):
        collate([replace(row, book=replace(book, scope=replace(book.scope, split="development")))], tok)
    long = replace(record, text="The kite log. " * 30)
    assert collate([replace(row, book=Book(book.scope, (long,)))], tok).memory is None
    with pytest.raises(ValueError):
        collate([replace(row, ids=(1,) + row.ids[1:])], tok)


def test_update_contract(tok):
    s = initial()
    a, p, eight = prepared_update(s, tok, None, 8, fixture=True)
    b, q, four = prepared_update(s, tok, None, 4, fixture=True)
    assert s == initial() and a == b and p == q
    assert len(eight) == 4 and len(four) == 8
    assert sum(m.stats["scored"][0] for m in eight) == sum(m.stats["scored"][0] for m in four)


@pytest.mark.parametrize("skill", range(13))
def test_matched_development_cases(skill):
    class Letters:
        def encode(self, text):
            return text.split()

    g = WorldGenerator(42)
    ps = list(cases(g, 2, 7, skill, 1, Letters()))
    assert ps
    for p in ps:
        assert p.request.book.scope.split == "development"
        assert set(asdict(p.request)) == {"book", "query", "context"}
        alternate = variant(p, True, 1)
        assert alternate.expected == p.expected and alternate.request.query != p.request.query


def test_api_and_metric_allowlist(tmp_path):
    assert dashboard_check(tmp_path)["local"]
    root = tmp_path / "demo"
    fixture(root)
    path = root / "events.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["metrics"]["raw"] = "secret"
    path.write_text("".join(json.dumps(v) + "\n" for v in rows))
    data = dashboard(tmp_path, "demo")
    assert "secret" not in json.dumps(data)
    assert set(data["events"][0]["metrics"]) == KEYS
    assert len(data["skills"]) == len(SKILLS)
    for name in ("..", "demo/../../", "%2f", "C:", "demo\\other"):
        with pytest.raises(ValueError):
            dashboard(tmp_path, name)


@pytest.mark.gpu
def test_disposable_capacity():
    from dev_slm.train.readiness import gpu
    from dev_slm.train.trainer import build_model_from_tier

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    t = DevelopmentalTokenizer.train(["A lamp, kite, drum and wagon."] * 10, vocab_size=768)
    model = build_model_from_tier("m3", "M3-2M-UNIFIED")
    for size in (4, 8):
        assert gpu(t, model, size)["measurements"]["prefix_lm"]["finite"]
    assert all(p.grad is None for p in model.parameters())
