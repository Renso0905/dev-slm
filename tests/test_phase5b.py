import pytest

from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.eval.world_probes import acquisition
from dev_slm.train.development import REVIEWS, SKILLS, apply_review, initial, selected, ticket


def test_only_identifiable_dose():
    g = WorldGenerator(1701)
    for j in range(64):
        for d, dose in enumerate((8, 4, 2)):
            pair = list(cases(g, j % 4, j, 12, d, None))
            assert [int(x.variant) for x in pair] == [dose] * 2
            assert {x.family for x in pair} == {"acquisition", "acquisition_reverse"}
        requests = list(acquisition(g, j % 4, j))
        assert len({x.split()[0] for x in requests[4].request.context.splitlines()[:2]}) == 2


def test_finite_ladders():
    s = initial()
    for u in REVIEWS:
        s["update"] = u
        v = [64, 64]
        results = {SKILLS[i]: dict(families=64, names=v, wording=v, baseline=[1024, 1024]) for i in selected(u)}
        ret = {f"{i}/{b['difficulty']}": {"screen": v} for i, k in enumerate(s["skills"]) for b in k["baselines"]}
        apply_review(s, dict(**ticket(s, "a"), results=results, retention=ret), "a")
    assert all(k["difficulty"] <= 2 for k in s["skills"])
    assert s["skills"][0]["capped"] and len(s["skills"][0]["baselines"]) == 3


def test_boundaries():
    from dev_slm.data.events import prediction

    assert [prediction(k) for k in [95, 96, 124, 125, 252, 253]] == [94, 99, 127, 128, 255, 256]


def test_unauthorized():
    from dev_slm.train.pilot import bounded

    called = []
    with pytest.raises(PermissionError):
        bounded(None, 0, lambda i: called.append(i))
    assert not called


def test_signal():
    from dev_slm.data.events import scene
    from dev_slm.tokenizer import DevelopmentalTokenizer

    t = DevelopmentalTokenizer.train(["blue red lamp wagon"] * 30, vocab_size=768)
    w = dict(
        id=42,
        world=8,
        source="actions",
        skill=7,
        memory=True,
        cursor=3,
        layout="causal_ntp",
        difficulty=0,
        retrieval=10,
    )
    a = scene(w, t)
    b = scene(w, t, edit="binding")
    assert a.events[0].answer != b.events[0].answer
    assert a.ids[: a.events[0].start] == b.ids[: b.events[0].start]
    assert a.events[0].start >= 125
    assert a.structure != scene(dict(w, difficulty=1), t).structure
