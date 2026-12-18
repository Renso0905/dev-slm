"""Short reviews must preserve conclusive decisions and leave timeouts neutral."""

from copy import deepcopy
from functools import cache
from types import SimpleNamespace

import pytest

import readout_budget as budget
import readout_journal as journal
import train_readout as tr
from dev_slm.train import development as d
from training5r.ledger import empty


@cache
def before_review(u):
    state = d.initial()
    for update in range(1, u + 1):
        d.plan_update(state)
        if update in d.REVIEWS and update < u:
            d.apply_review(state, dict(**d.ticket(state, "prior"), results={}, retention={}), "prior")
    return state


def pending(u=400):
    return deepcopy(before_review(u))


def simulate(monkeypatch, state, correct, cost=0, group_size=1):
    clock = [0]
    order = []
    reader = SimpleNamespace(tokenizer=None)
    monkeypatch.setattr(budget, "monotonic", lambda: clock[0])
    monkeypatch.setattr(budget, "variant", lambda p, style, level: (p, style))

    def cases(g, domain, j, i, level, tok):
        for n in range(2 if i == 12 else group_size):
            yield SimpleNamespace(index=j, skill=i, family=n)

    def trial(reader, question, *, calls, rank):
        assert not rank and calls == 4
        order.append(reader.skill)
        clock[0] += cost
        return dict(correct=correct(*question)), None

    monkeypatch.setattr(budget, "cases", cases)
    monkeypatch.setattr(budget, "trial", trial)
    ticket = d.ticket(state, "snapshot")
    result, timing = budget.collect(reader, state, ticket, 0)
    return result, timing, order


@pytest.mark.parametrize("u,limit", [(400, 300), (700, 300), (763, 900), (1526, 900), (2289, 900), (3052, None)])
def test_limits(u, limit):
    assert budget.seconds(u) == limit


@pytest.mark.parametrize("u", [400, 763])
def test_early_misses_match_exhaustive_controller(monkeypatch, u):
    state = pending(u)
    state["skills"][3].update(misses=1)
    state["skills"][4].update(passes=1)
    expected = deepcopy(state)
    summary, times, order = simulate(monkeypatch, state, lambda p, style: False, group_size=8)
    assert len(order) == times["responses"] == 13 * len(d.selected(u))
    assert not times["unfinished"]
    full = deepcopy(summary)
    for r in full["results"].values():
        r.update(families=64, names=[0, 64], wording=[0, 64])
    d.apply_review(expected, full, "snapshot")
    budget.apply_bounded(state, summary, "snapshot")
    for i in d.selected(u):
        s = state["skills"][i]
        for field in ("passes", "misses", "difficulty", "reason"):
            assert s[field] == expected["skills"][i][field]
        record = s["history"][-1]
        assert record["early_failure"] and record["names"]["families"] == 13
        assert record["wording"]["rate"] is None
    assert d.plan_update(state) == d.plan_update(expected)


@pytest.mark.parametrize("names,words,passed", [(52, 45, True), (51, 64, False), (64, 44, False), (64, 45, True)])
def test_exact_thresholds(monkeypatch, names, words, passed):
    state = pending()
    summary, _, _ = simulate(monkeypatch, state, lambda p, style: p.index >= 64 - (words if style else names))
    result = summary["results"]["observable"]
    if names == 51:
        assert result["names"] == [0, 13] and result["wording"] == [0, 0]
    if words == 44:
        assert result["wording"] == [0, 20]
    budget.apply_bounded(state, summary, "snapshot")
    skill = state["skills"][3]
    assert skill["passes"] == int(passed) and skill["misses"] == int(not passed)


def test_timeout_mid_family_does_not_change_streaks(monkeypatch):
    state = pending()
    state["skills"][3]["passes"] = 1
    state["skills"][4]["misses"] = 1
    result, timing, order = simulate(monkeypatch, state, lambda p, style: True, cost=110, group_size=3)
    assert order == ["observable", "arbitrary", "observable"]
    assert set(timing["unfinished"]) == set(order)
    assert all(r["families"] == 0 for r in result["results"].values())
    budget.apply_bounded(state, result, "snapshot")
    assert state["skills"][3]["passes"] == state["skills"][4]["misses"] == 1
    assert state["skills"][3]["reason"] == state["skills"][4]["reason"] == "provisional"


def test_completed_miss_survives_other_timeout(monkeypatch):
    state = pending()
    summary, timing, _ = simulate(monkeypatch, state, lambda p, style: p.skill == 4, cost=10)
    assert timing["unfinished"] == ["arbitrary"]
    budget.apply_bounded(state, summary, "snapshot")
    assert state["skills"][3]["misses"] == 1
    assert state["skills"][4]["misses"] == state["skills"][4]["passes"] == 0


@pytest.mark.parametrize("cost,expected_level", [(1, 0), (0, 1)])
def test_no_promotion_without_finished_baseline(monkeypatch, cost, expected_level):
    state = pending()
    state["skills"][0]["difficulty"] = 1
    state["skills"][3]["passes"] = 1
    summary, _, _ = simulate(monkeypatch, state, lambda p, style: True, cost=cost)
    budget.apply_bounded(state, summary, "snapshot")
    s = state["skills"][3]
    assert s["difficulty"] == expected_level and s["passes"] == 1 - expected_level
    assert len(s["baselines"]) == expected_level


def test_incomplete_retention_expansion_is_provisional(monkeypatch):
    state = pending()
    state["skills"][0]["baselines"] = [dict(difficulty=0, score=d.count(1024, 1024))]
    summary, timing, _ = simulate(monkeypatch, state, lambda p, style: False, cost=1)
    assert timing["unfinished"] == ["0/0"]
    assert 0 < summary["retention"]["0/0"]["extra"][1] < 960
    budget.apply_bounded(state, summary, "snapshot")
    assert state["skills"][3]["reason"] == "provisional"
    assert state["skills"][3]["misses"] == 0


def test_retention_veto_does_not_penalize_a_timed_out_baseline(monkeypatch):
    state = pending()
    state["skills"][0].update(difficulty=1, baselines=[dict(difficulty=0, score=d.count(1024, 1024))])
    state["skills"][3].update(passes=1)
    summary, _, _ = simulate(monkeypatch, state, lambda p, style: p.skill != 0)
    summary["results"]["observable"]["baseline"] = [800, 800]
    budget.apply_bounded(state, summary, "snapshot")
    skill = state["skills"][3]
    assert skill["passes"] == 1 and skill["misses"] == skill["difficulty"] == 0
    assert skill["reason"] == "provisional" and not skill["baselines"]
    assert state["skills"][4]["misses"] == 1


@pytest.mark.parametrize("field", ["battery", "validation"])
def test_replay_rejects_intermediate_reports_and_missing_finals(field):
    from release5u.journal import Position

    contract = dict(mode="production")
    for u in (763, 3052):
        previous = Position(cursor=SimpleNamespace(update=u - 1))
        report = {} if u == 3052 else None
        event = dict(
            previous=previous.chain,
            weights="a" * 64,
            delivery={},
            health={},
            contract=d.digest(contract),
            feedback={},
            battery=report,
            validation=report,
        )
        event[field] = None if u == 3052 else {}
        with pytest.raises(ValueError, match="evaluation boundary"):
            journal.transition(previous, event, None, contract)


def test_reject_impossible_evidence(monkeypatch):
    state = pending()
    result, _, _ = simulate(monkeypatch, state, lambda p, style: False)
    result["results"]["observable"]["names"] = [0, 14]
    with pytest.raises(ValueError, match="Late stop"):
        budget.apply_bounded(state, result, "snapshot")


@pytest.mark.parametrize("u", [306, 400, 763, 1526, 2289, 3000, 3052])
def test_only_final_step_validates_and_generalizes(monkeypatch, u):
    model = object()
    corpus = SimpleNamespace(tok=None, monitor={})
    pos = SimpleNamespace(weights="before", state={}, cursor=SimpleNamespace(update=u - 1), chain="")
    weights = iter(["before", "after", "after"])
    monkeypatch.setattr(tr.rt, "_fingerprint", lambda model: next(weights))
    plan = dict(update=u, save=u in d.SAVES, review_seed=42)
    monkeypatch.setattr(tr, "prepare", lambda *args: ({}, None, plan, None, {}))
    monkeypatch.setattr(tr, "update", lambda *args: dict(loss=1, gradient_norm=1))
    monkeypatch.setattr(tr, "review", lambda *args, bounded: (dict(bounded=bounded), {}))
    monkeypatch.setattr(tr.rt, "ordinary", lambda *args: (1, 6))
    monkeypatch.setattr(tr, "battery", lambda *args: {"trials": 9})
    monkeypatch.setattr(journal, "append", lambda root, pos, event, *args: event)
    corpus.allocation = None
    event = tr.step((model,), corpus, pos, {}, lambda: None, [])
    assert (event["validation"] is not None) == (u == 3052)
    assert (event["battery"] is not None) == (u == 3052)
    assert event["feedback"] == (dict(bounded=u != 3052) if u in d.REVIEWS else None)


def test_validation_accounting(monkeypatch):
    from training5r.stream import NAMES

    def row(u):
        windows = dict.fromkeys(NAMES, 0)
        windows["english"] = 32
        targets = dict.fromkeys(NAMES, 0)
        targets["english"] = 31880
        stats = dict.fromkeys(empty()["stats"], 0)
        stats.update(physical=32768, compute_positions=32768)
        return dict(update=u, width=8, windows=windows, targets=targets, heads=[31880, 0, 0, 0], stats=stats)

    monitor = dict(targets=123)
    measurement = dict(vocabulary_loss=3.0, monitor=d.digest(monitor), validation_targets=123)
    prior = dict(empty(), update=762, best=4.95, observations=5)
    after = journal.review_totals(prior, row(763), None, monitor)
    assert after["best"] == prior["best"] and after["observations"] == 5
    assert after["windows"]["english"] == 32
    with pytest.raises(ValueError):
        journal.review_totals(prior, row(763), measurement, monitor)
    prior.update(update=3051)
    with pytest.raises(ValueError):
        journal.review_totals(prior, row(3052), None, monitor)
    after = journal.review_totals(prior, row(3052), measurement, monitor)
    assert after["best"] == 3 and after["observations"] == 6
