"""Boundary, adaptive progression, underdetermination and restart fixtures."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from dev_slm.data.decision import inspect_event
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.events import Event, prediction, scene
from dev_slm.data.worlds import Book, WorldGenerator
from dev_slm.eval.development_review import measure
from dev_slm.eval.transfer_metrics import answerable
from dev_slm.eval.world_probes import acquisition
from dev_slm.memory.library import Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import REVIEWS, SKILLS, apply_review, initial, selected, ticket
from dev_slm.train.pilot import bounded


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(
        ["lamp lamp label the lamp is blue red blue directions lamp."] * 50, vocab_size=768
    )


@pytest.mark.parametrize("prefix", [False, True])
def test_boundary(tok, prefix):
    a = tok.encode("lamp")[0]
    b = tok.encode("red")[0]
    r = Record("facts", "key", "semantic", "lamp red.", "guide")
    for k in [0, 95, 96, 124, 125, 252, 253, 900]:
        ids = [a] * 300
        if k < len(ids):
            ids[k] = b
        row = Observation(
            Book(Scope("red", "train"), (r,)), tuple(ids), "naming", "prefix_lm" if prefix else "causal_ntp", True
        )
        x = collate([row], tok)
        event = Event("name", k, (b,), (r.uid,), "book", "lamp")
        report = inspect_event(x, row, tok, event)
        assert report["position"] == prediction(k)
        assert report["scored"] == (k < 300 and k > 0 and (not prefix or k >= 96))
        if k < 300:
            assert report["sufficient"] == ((prefix and k > 0) or k >= 125)
            assert report["copy"] == (k >= (96 if prefix else 125))


def test_spans_and_actual_source(tok):
    for n in (1, 2, 12, 13):
        text = " ".join(["red"] * n)
        ids = tuple(tok.encode(text))
        assert len(ids) == n
        rec = Record("log", "tag", "episodic", f"lamp {text}.", "source")
        for length in (95, 96, 97):
            full = replace(rec, text=" ".join(["lamp"] * (length - n) + ["red"] * n))
            assert len(tok.encode(full.text)) == length
            # The two records end and start in separate pools of legal origins.
            pre = tuple(tok.encode("blue " * 65 + "lamp " + "blue " * 65))
            row = Observation(
                Book(Scope("demo", "train"), (full,)), pre + ids + (31,) * 50, "naming", "causal_ntp", True
            )
            report = inspect_event(
                collate([row], tok), row, tok, Event("name", len(pre), ids, (full.uid,), "book", "lamp")
            )
            assert report["copy"] == (length <= 96 and n <= 12)


def test_no_join_or_stale(tok):
    one = Record("log", "t", "episodic", "lamp red", "x")
    other = Record("log", "u", "episodic", "red lamp", "y")
    prefix = tuple(tok.encode("lamp " * 150))
    pair = tuple(tok.encode("red red"))
    event = Event("name", len(prefix), pair, (one.uid,), "book", "lamp")
    for rows in [(one, other), (one, replace(one, text="lamp blue", version=2)), ()]:
        row = Observation(Book(Scope("r", "train"), rows), prefix + pair, "naming", "causal_ntp", True)
        b = collate([row], tok)
        x = inspect_event(b, row, tok, event)
        assert not x["copy"]
        if rows != (one, other):
            assert not x["sufficient"]


def test_no_instrument_effect(tok):
    w = dict(
        id=3, world=1, skill=2, source="naming", difficulty=0, memory=True, layout="prefix_lm", retrieval=7, cursor=0
    )
    a = scene(w, tok).public(w)
    audited = collate([a], tok)
    plain = collate([replace(a, events=())], tok)
    assert audited.origins == plain.origins
    for key in ("input_ids", "ntp_labels", "mtp_labels", "attention_allow_mask"):
        np.testing.assert_array_equal(getattr(plain.batch, key), getattr(audited.batch, key))
    if plain.memory:
        torch.testing.assert_close(plain.memory.origins, audited.memory.origins)


def test_acquisition_identifiability(tok):
    class Flipped(WorldGenerator):
        def world(self, domain, index):
            w = super().world(domain, index)
            return replace(w, rule=1 - w.rule)

    for i in range(64):
        for a, b in zip(acquisition(WorldGenerator(1701), i % 4, i), acquisition(Flipped(1701), i % 4, i), strict=True):
            assert a.expected != b.expected
            assert (a.request == b.request) == (a.variant == "0")
            assert answerable(dict(family=a.family, variant=a.variant, expected=a.expected)) == (int(a.variant) >= 2)
            assert len(tok.encode(a.request.prompt)) + 20 <= 1024


def test_scripted_reader(tok, monkeypatch):
    from dev_slm.eval import development_review as dr

    class Script:
        tokenizer = tok

    def respond(reader, p, **kwargs):
        mapping = {}
        add = p.request.query.split(" adds a fixed amount")[0].split()[-1]
        for line in p.request.context.splitlines():
            if " gives " in line:
                op, x, _, y = line.split()[:4]
                mapping[op] = int(y.strip(".")) + (-int(x) if op == add else int(x))
        order = p.request.query.split("Apply ")[1].split(".")[0].split(" then ")
        value = 6
        for op in order:
            if op not in mapping:
                break
            value = mapping[op] + (value if op == add else -value)
        result = str(value) if set(order) <= mapping.keys() else "unknown"
        return dict(correct=result == p.expected, answer_ids=1), None

    monkeypatch.setattr(dr, "trial", respond)
    for d in range(3):
        m = measure(Script(), 42, 12, d, 64)
        assert m["names"] == m["wording"] == [64, 64]
    for bad in ("acquisition_reverse", "acquisition", "both"):
        monkeypatch.setattr(
            dr,
            "trial",
            lambda reader, p, **kw: (
                dict(correct=p.variant == "0" or bad not in (p.family, "both"), answer_ids=1),
                None,
            ),
        )
        assert measure(Script(), 42, 12, 0, 64)["names"] == [0, 64]


@pytest.mark.parametrize("a,b,ok", [(51, 45, False), (52, 44, False), (52, 45, True)])
def test_exact_cutoffs(a, b, ok):
    s = initial()
    for i in (9, 10, 11):
        s["skills"][i]["difficulty"] = 1
    for u in REVIEWS:
        s["update"] = u
        r = {}
        if 12 in selected(u):
            r[SKILLS[12]] = dict(names=[a, 64], wording=[b, 64], families=64, baseline=[1024, 1024])
        apply_review(s, dict(**ticket(s, "x"), results=r, retention={}), "x")
        if u == 763:
            break
    # Give enough eligible pairs for the rotating ticket schedule.
    assert bool(s["skills"][12]["difficulty"]) == ok


def test_spy():
    calls = []
    g = dict(decision="authorize", first=1, last=100)
    assert bounded(g, 0, calls.append) == 31 and calls == list(range(1, 32))
    assert bounded(g, 0, calls.append, guard=lambda u: False) == 0
    with pytest.raises(PermissionError):
        bounded(g, 100, calls.append)
    assert len(calls) == 31


@torch.inference_mode()
def test_future_edit_preserves_causal_read_and_logits(tok):
    from dev_slm.train.development import Pilot
    from dev_slm.train.trainer import build_model_from_tier

    rec = Record("log", "k", "semantic", "lamp red.", "file")
    ids = tuple(tok.encode("lamp " * 310))
    row = Observation(Book(Scope("x", "train"), (rec,)), ids, "naming", "causal_ntp", True)
    change = replace(row, ids=ids[:252] + tuple(tok.encode("blue " * 58)))
    p, q = (collate([x], tok) for x in (row, change))
    assert p.origins == q.origins
    torch.testing.assert_close(p.memory.origins[:, :2], q.memory.origins[:, :2])
    model = build_model_from_tier("m3", Pilot().tier).eval()

    def run(batch):
        return model.forward_logits(
            torch.from_numpy(batch.batch.input_ids),
            num_loops=2,
            mem_batch=batch.memory,
            attention_allow_mask=torch.from_numpy(batch.batch.attention_allow_mask),
        )[0]

    torch.testing.assert_close(run(p)[:, :256], run(q)[:, :256], rtol=0, atol=0)


def test_partial_support_cannot_pass(tok):
    one = Record("log", "a", "episodic", "lamp blue.", "log")
    row = Observation(Book(Scope("x", "train"), (one,)), tuple(tok.encode("lamp " * 260)), "naming", "causal_ntp", True)
    event = Event("route", 150, (row.ids[150],), (one.uid, "log/b@1"), "book", "lamp")
    x = inspect_event(collate([row], tok), row, tok, event)
    assert x["partial"] and not x["sufficient"]
    with pytest.raises(ValueError, match="Incomplete support"):
        collate([replace(row, events=(event,))], tok)


def test_symbol_level_bands(tok):
    from dev_slm.train.readiness import symbol_bands

    assert symbol_bands(tok) == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
