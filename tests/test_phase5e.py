"""Regressions for the Phase 5D review, using synthetic or development data only."""

import pytest

from dev_slm.data.events import scene
from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import telemetry


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(["kite lamp drum wagon red blue right name tag."] * 40, vocab_size=768)


def window(i, skill, source, d=0):
    return dict(
        id=i,
        skill=skill,
        source=source,
        difficulty=d,
        layout="prefix_lm",
        memory=True,
        retrieval=3,
        cursor=i,
        delivered="emerging",
    )


def test_four_rules(tok):
    for d in range(3):
        for i in range(12):
            a = scene(window(i, 12, "conventions", d), tok)
            assert len(set(a.structure["operators"])) == 4
            assert len(a.events) == 2


@pytest.mark.parametrize("i,source,code", [(7, "actions", 17), (2, "naming", 17), (6, "relations", 11)])
def test_missing_history(i, source, code, tok):
    w = window(152, i, source)
    a = scene(w, tok)
    b = scene(dict(w, retrieval=code), tok)
    assert a.ids[: a.events[0].start] == b.ids[: b.events[0].start]
    assert b.events[0].kind == "missing"


def test_retirement(tok):
    names = set()
    for i in range(24):
        a = scene(window(i, 2, "naming", 2), tok)
        old = next(r for r in a.book.records if r.key == "tag" and r.version == 1)
        name = old.text.split(": ")[-1][:-1]
        names.add(name)
        assert name in tok.decode(list(a.ids[: a.events[0].start]))
    assert len(names) > 4


@pytest.mark.parametrize("skill", [2, 5, 8, 10])
def test_probes(skill, tok):
    group = list(cases(WorldGenerator(42), 0, 0, skill, 2, tok))
    if skill == 2:
        assert any(any(" means " in r.text for r in p.request.book.records) for p in group)
    elif skill == 5:
        assert any(len(p.request.book.records) > 2 for p in group)
    elif skill == 8:
        assert len(set((p.request.prompt, tuple(r.text for r in p.request.book.records)) for p in group)) == len(group)
    else:
        assert any(len(p.request.book.records) > 2 for p in group)


def test_change_before_save(tmp_path):
    telemetry.commit(tmp_path, dict(update=1), "simulation", {"physical": 32768})
    path = tmp_path / "events.jsonl"
    path.write_bytes(path.read_bytes().replace(b"32768", b"123"))
    with pytest.raises(ValueError):
        telemetry.evidence(tmp_path, 1)


def test_uncheckpointed_history(tmp_path):
    from dev_slm.train.development import Pilot
    from dev_slm.train.development_runtime import resume, save
    from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW
    from dev_slm.train.scenarios import advance_plan, initial
    from dev_slm.train.trainer import build_model_from_tier

    model = build_model_from_tier("m3", Pilot().tier)
    runtime = (model, HybridMuonAdamW(model, lr=0.001, weight_decay=0.1), CooldownEMA(model, start_step=2442), None)
    s = initial()
    for u in range(1, 101):
        advance_plan(s, "pass")
        telemetry.commit(tmp_path, s, "simulation", dict(physical=32768, loss=7.25))
        if u == 31:
            save(tmp_path, s, runtime, {}, "fixture", dict(update=u))
            s, _ = resume(tmp_path, runtime, {}, "fixture")
    ptr = (tmp_path / "latest.json").read_bytes()
    path = tmp_path / "events.jsonl"
    clean = path.read_bytes()
    for field, value in [(b"32768", b"123"), (b"7.25", b"8.25")]:
        lines = clean.splitlines(keepends=True)
        lines[49] = lines[49].replace(field, value)
        path.write_bytes(b"".join(lines))
        with pytest.raises(ValueError, match="drift"):
            save(tmp_path, s, runtime, {}, "fixture", dict(update=100))
        assert (tmp_path / "latest.json").read_bytes() == ptr
    path.write_bytes(clean)
    save(tmp_path, s, runtime, {}, "fixture", dict(update=100))
    assert resume(tmp_path, runtime, {}, "fixture")[0] == s


@pytest.mark.parametrize("level", range(3))
def test_question_changes_answer_without_changing_owner_cues(tok, level):
    from dev_slm.eval.development_review import variant

    for alt in (False, True):
        pairs = [
            variant(p, alt, level)
            for p in cases(WorldGenerator(88), 0, 0, 1, level, tok)
            if p.family.startswith("binding_")
        ]
        assert len(pairs) == 4
        for a, b in (pairs[:2], pairs[2:]):
            assert a.request.book == b.request.book and a.expected != b.expected
            assert a.request.query.replace("first", "second") == b.request.query
