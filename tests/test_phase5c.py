"""Learning signal regressions. No training or protected evaluations."""

from collections import Counter
from dataclasses import replace

import pytest

from dev_slm.data.development_stream import collate
from dev_slm.data.events import scene
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import initial, plan_update


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        [
            "lamp red blue kite bear snow iron silk light gives "
            "wagon drum green yellow silver brown gold white black pink east west "
            " north south upper "
            "lower front back silk iron wood glass "
            "stone paper clay steel cool warm hard soft "
            "thin thick high low shows disconnected"
        ]
        * 30,
        vocab_size=768,
    )


def request(i, **kw):
    w = dict(
        id=i,
        source="actions",
        layout="prefix_lm",
        memory=True,
        skill=7,
        difficulty=0,
        retrieval=3,
        cursor=i,
        fallback="empty_bucket",
        delivered="prerequisite",
    )
    return dict(w, **kw)


def test_necessary_links(tok):
    for depth in (2, 3):
        w = request(8831, preview="chain", links=depth)
        a = scene(w, tok)
        assert a.structure["links"] == depth
        for edit in ["binding", "manual"] + (["bridge"] if depth == 3 else []):
            b = scene(w, tok, edit=edit)
            assert a.ids[: a.events[0].start] == b.ids[: b.events[0].start]
            assert a.events[0].answer != b.events[0].answer
            assert sum(x != y for x, y in zip(a.book.records, b.book.records, strict=True)) == 1
            assert a.events[1].answer == b.events[1].answer


def test_preview_without_promotion():
    s = initial()
    counts = Counter()
    for i in range(80):
        for w in plan_update(s)["windows"]:
            counts[w.get("preview")] += 1
    assert min(counts[x] for x in ("chain", "route", "convention", "label")) > 5
    assert all(k["difficulty"] == 0 for k in s["skills"])


def test_forms(tok):
    rows = [scene(request(i, source="conventions", skill=12, preview="convention"), tok) for i in range(48)]
    assert len({r.structure.get("operators") for r in rows}) >= 24
    assert all(r.structure["links"] == 2 for r in rows)


def test_prefix_naming(tok):
    rows = []
    for i in range(8):
        w = request(i + 1, source="naming", skill=2, preview="label")
        a = scene(w, tok)
        cue = a.book.records[0].text.split(":")[0]
        assert cue in tok.decode(list(a.ids[:96]))
        rows.append(a.public(w))
    batch = collate(rows, tok)
    assert batch.stats["positives"] >= 2
    # Removing the private diagnostics cannot change a public target.
    plain = collate([replace(r, events=()) for r in rows], tok)
    assert batch.memory.target_pos_ep_idx.tolist() == plain.memory.target_pos_ep_idx.tolist()
    assert collate(rows[:1], tok).stats["positives"] == 0
    other = replace(rows[0], book=replace(rows[0].book, scope=replace(rows[0].book.scope, world="duplicate")))
    assert collate([*rows[:1], other, *rows[1:]], tok).memory.target_pos_ep_idx[:2].tolist() == [-1, -1]


def test_public_records_and_effective_routes(tok):
    from dev_slm.data.scorecard import missing, physical_response

    for i in range(1, 33):
        w = request(i, links=3, preview="chain", retrieval=1)
        a = scene(w, tok)
        for j, (station, tag) in enumerate(zip(*a.structure["attempts"][:2], strict=True)):
            color, depth = physical_response(a.book.records, station, tag)
            assert depth == 3 and tok.encode(color) == list(a.events[j].answer)
        for skill, source, retrieval in ((6, "relations", 11), (7, "actions", 17), (2, "naming", 17)):
            absent = request(i, source=source, skill=skill, retrieval=retrieval)
            missing(absent, tok, scene(absent, tok))
        w = request(i, skill=6, source="relations", preview="route", links=3)
        ref = scene(w, tok)
        for edit in ("binding", "sign1", "sign2"):
            other = scene(w, tok, edit=edit)
            assert ref.events[0].answer != other.events[0].answer
            assert ref.ids[: ref.events[0].start] == other.ids[: other.events[0].start]


def test_stalled_learner_keeps_stretch_and_composition():
    from dev_slm.train.scenarios import advance_plan

    s = initial()
    counts = Counter()
    for _ in range(400):
        for w in advance_plan(s, "miss")["windows"]:
            if w["bucket"] == "stretch":
                assert w["delivered"] == "stretch"
            if w["source"] == "evidence" and w["links"] == 3:
                counts["evidence"] += 1
            if w["preview"]:
                counts[w["preview"]] += 1
    assert min(counts[k] for k in ("route", "evidence", "chain", "convention", "label")) >= 50
    assert not any(k["difficulty"] for k in s["skills"])


def test_collision_checked_on_both_siblings(tok, monkeypatch):
    from dev_slm.data import events

    original = events.labels
    calls = []

    def fake(*args):
        calls.append(1)
        return ["z", "the"] if len(calls) == 1 else original(*args)

    monkeypatch.setattr(events, "labels", fake)
    a = scene(request(8111, source="naming", skill=2, preview="label"), tok)
    assert a.structure["label_redraws"] > 0
