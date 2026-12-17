"""Development-only regressions from the Phase 5C audit."""

import pytest

from dev_slm.data.events import scene
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import telemetry
from dev_slm.train.development import REVIEWS, SKILLS, apply_review, initial, selected, ticket


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        ["kite lamp drum wagon red blue warm cold right name label station."] * 40, vocab_size=768
    )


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


def test_rule_requires_second_symbol(tok):
    for i in range(8):
        w = window(i, 12, "conventions", 2)
        a, b = scene(w, tok), scene(w, tok, edit="operator")
        assert a.events[0].answer == b.events[0].answer
        assert a.events[1].answer != b.events[1].answer
        assert a.text.split("Under ")[0] == b.text.split("Under ")[0]


def test_alias_only_edit(tok):
    w = window(4, 2, "naming", 2)
    a, b = scene(w, tok), scene(w, tok, edit="alias")
    assert "filed under" not in a.text
    assert a.events[0].answer != b.events[0].answer
    assert a.ids[: a.events[0].start] == b.ids[: b.events[0].start]
    assert [r.key for r in a.book.records if r not in b.book.records] == ["alias"]


def test_observed_measurement(tok):
    w = window(4, 3, "relations", 1)
    assert scene(w, tok).events[0].answer != scene(w, tok, edit="measurement").events[0].answer


def levels(miss=None):
    s = initial()
    for u in REVIEWS:
        s["update"] = u
        results = {}
        for i in selected(u):
            pair = [0 if (i, u) == miss else 64, 64]
            results[SKILLS[i]] = dict(families=64, names=pair, wording=pair, baseline=[1024, 1024])
        retention = {
            f"{i}/{b['difficulty']}": {"screen": [64, 64]} for i, k in enumerate(s["skills"]) for b in k["baselines"]
        }
        apply_review(s, dict(**ticket(s, "fixture"), results=results, retention=retention), "fixture")
    return s["skills"]


def test_better_scores_never_delay_promotion():
    perfect = levels()
    assert perfect[12]["difficulty"] >= levels((12, 305))[12]["difficulty"]
    assert {b["difficulty"] for b in perfect[12]["baselines"]} == {0, 1, 2}


def test_integrity(tmp_path):
    telemetry.commit(tmp_path, dict(update=1), "simulation", {"physical": 32768})
    pin = telemetry.evidence(tmp_path, 1)
    (tmp_path / "events.jsonl").write_text('{"update":1,"metrics":{"physical":123}}\n')
    with pytest.raises(ValueError):
        telemetry.rewind(tmp_path, 1, pin)


def test_composition_anchor():
    from dev_slm.data.worlds import WorldGenerator
    from dev_slm.eval.world_probes import relations

    for p in relations(WorldGenerator(42), 0, 0):
        if p.family.startswith("links_"):
            edges = [r.text.rstrip(".").split() for r in p.request.book.records]
            assert len({x[0] for x in edges} - {x[-1] for x in edges}) >= 2


def test_committed_prefix_and_quarantine(tmp_path):
    from dev_slm.train.scenarios import advance_plan

    s = initial()
    for u in range(1, 101):
        advance_plan(s, "pass")
        telemetry.commit(tmp_path, s, "simulation", {"physical": 32768})
        if u == 31:
            pin = telemetry.evidence(tmp_path, u)
    review = tmp_path / "reviews/100.json"
    active = telemetry.evidence(tmp_path, 100)
    raw = review.read_bytes()
    review.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        telemetry.rewind(tmp_path, 100, active)
    review.write_bytes(raw)
    (tmp_path / "reviews/battery-305.json").write_text("{}")
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(b'{"torn":')
    telemetry.rewind(tmp_path, 31, pin)
    assert len((tmp_path / "events.jsonl").read_bytes().splitlines()) == 31
    assert not list((tmp_path / "reviews").glob("*.json"))
    assert len(list((tmp_path / "quarantine").rglob("*.json"))) == 2
    telemetry.rewind(tmp_path, 31, pin)


def test_export_only_recovery(tmp_path, monkeypatch):
    from dev_slm.train import pilot
    from dev_slm.train.development import digest

    root = tmp_path
    pointer = root / "latest.json"
    pointer.write_text('{"update":3052}')
    (root / "phase-3052.json").write_bytes(pointer.read_bytes())
    (root / "run_manifest.json").write_text('{"mode":"live"}')
    grant = dict(decision="finalize", first=3052, last=3052, resume_sha256=pilot.sha(pointer))
    contract = dict(revision="fixture", plan="fixture")
    counters = dict(update=3052, contract=digest(contract), revision="fixture", weights="fixture")
    monkeypatch.setattr(pilot, "_fingerprint", lambda _: "fixture")
    monkeypatch.setattr(pilot.rt, "advance", lambda *args, **kw: pytest.fail("No update dispatch"))
    calls = []

    def spy(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 1:
            raise OSError("simulated interruption")
        return {"status": "fixture"}

    monkeypatch.setattr(pilot, "export_ema", spy)

    def finish(g):
        return pilot.finalize(root, g, (None, None, None), dict(update=3052), counters, {}, contract)

    for bad in (dict(grant, decision="authorize"), dict(grant, resume_sha256="0" * 64), dict(grant, first=3051)):
        with pytest.raises(PermissionError):
            finish(bad)
    with pytest.raises(OSError):
        finish(grant)
    assert finish(grant) == {"status": "fixture"}
    assert calls == [root / "evaluation-ema.pt"] * 2
    assert pilot.sha(pointer) == grant["resume_sha256"]


def test_public_acquisition_pairs():
    from dev_slm.data.worlds import WorldGenerator
    from dev_slm.eval.world_probes import acquisition

    g = WorldGenerator(127)
    for j in range(32):
        rows = list(acquisition(g, j % 4, j))
        twins = list(acquisition(g, j % 4, j, change_unseen=True))
        for p, t in zip(rows, twins, strict=True):
            assert p.expected != t.expected
            assert (p.request == t.request) == (int(p.variant) < 2)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a.expected != b.expected and a.request.context == b.request.context
            assert len(a.request.context.splitlines()) == int(a.variant)
            assert sorted(a.request.query.split("Apply ")[1].split(".")[0].split(" then ")) == sorted(
                b.request.query.split("Apply ")[1].split(".")[0].split(" then ")
            )
