"""Only public V2 examples. No real checkpoint or external suite is required."""

import json
import re
from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from benchmark_v2.access import inspect
from benchmark_v2.audit import possible, verify_case, verify_panel
from benchmark_v2.forms import OPERATIONS, SIX, TURNS, choices, panel, reorder, trial, worlds
from benchmark_v2.record import ROOT, capture, history, log_hash, publish, read_prefix
from benchmark_v2.reference import parse, reference
from benchmark_v2.score import controls, mark, results


class Words:
    """Tiny deterministic stand-in for fast CPU tests of library packing."""

    pad_id = 0
    _tok = None

    def __init__(self):
        self._tok = self
        self.ids = {}

    def to_str(self):
        return "public-test"

    def encode(self, s):
        return [self.ids.setdefault(w, len(self.ids) + 1) for w in re.findall(r"\w+|[^\w\s]", s)]


@pytest.fixture(scope="module")
def observations():
    tok = Words()
    return tok, [(t, inspect(t, tok)) for t in panel()]


def perfect(entries):
    return [mark(t, reference(d.view), d.supported) for t, d in entries]


def test_cross_and_binding():
    blueprint = json.loads((ROOT / "configs/phase5m_blueprint.json").read_bytes())["core"]
    assert tuple(blueprint["paired_conditions"]) == SIX
    assert {v for a, v in TURNS if v not in SIX} == set(blueprint["other_turns"])
    assert {(w.op, w.depth, w.surface) for w in worlds()} == set(product(OPERATIONS, (2, 3), ("ordinary", "invented")))
    turns = panel()
    assert turns == panel() and len({t.key for t in turns}) == len(turns) == 320
    assert Counter(t.world.number for t in turns) == dict.fromkeys(range(16), 20)
    assert sum(reorder(w) for w in worlds()) == 8
    for i, t in enumerate(turns):
        if t.variant == "restored":
            prior = turns[i - 1]
            assert prior.variant == "missing" and prior.world == t.world
            assert "xyz" in history(t, {"key": prior.key, "raw": "xyz"})
            with pytest.raises(ValueError):
                history(t, None)
        else:
            assert history(t, {"raw": "xyz"}) == ""


def test_observed_text_verifies_every_edit(observations):
    tok, entries = observations
    audit = verify_panel(entries, tok)
    assert audit["necessary_link_removals"] == 480
    assert audit["matched_goals"] == 32 and audit["single_record_changes"] == 64
    assert audit["reference_agreement"] == 320
    assert all(d.supported is None for t, d in entries if t.variant in ("decoy", "no_source", "scope"))
    for t, d in entries:
        if t.variant == "rule":
            assert f"paper/r{t.world.depth - 1}@2" in d.visible
            assert f"paper/r{t.world.depth - 1}@1" not in d.visible
        if t.variant == "missing":
            assert possible(t, d.view) == set(choices(t.world))
            assert not mark(t, "unknown", True).correct
        if t.variant == "scope":
            assert not any(c.uid in d.visible for c in t.cards if c.denied)


def test_resets_and_fail_closed(observations):
    tok, entries = observations
    t, d = next((t, d) for t, d in entries if t.variant == "search")
    assert inspect(t, tok) == d
    assert not inspect(trial(t.world, "fixed_library", "no_source"), tok).visible
    with pytest.raises(ValueError):
        inspect(t, tok, "out of scope")
    with pytest.raises(ValueError):
        verify_case(replace(t, expected="wrong"), d)
    with pytest.raises(ValueError):
        verify_case(t, replace(d, view=replace(d.view, records=())))
    with pytest.raises(ValueError):
        verify_case(t, replace(d, supported=False))
    with pytest.raises(ValueError):
        verify_panel(entries[:-1], tok)


def test_grammar():
    assert parse(" Need the alias section? ") == "need alias"
    assert parse("The reports conflict.") == "conflict"
    assert parse("cannot determine") == "unknown"
    assert parse("NIV.") == "niv"
    for s in ("", "unknown but Mia", "Kim or Mia", "Mia. Kim.", "Mia\nKim", "Mia/Kim", "need", "unknown conflict"):
        assert parse(s) == "invalid"


def test_raw_guess_does_not_pass_and_missing_never_shrinks_denominator(observations):
    marks = perfect(observations[1])
    assert results(marks)["completions"]["all_twenty"] == 16
    i = next(i for i, m in enumerate(marks) if m.trial.variant == "goal" and m.trial.access == "fixed_library")
    t = marks[i].trial
    marks[i] = mark(t, t.expected, False)
    s = results(marks)
    assert s["primary"] == 15 and s["completions"]["fixed_library_raw"] == 16
    assert s["paired_sixes"]["supplied_only"] == 1 and s["completions"]["all_twenty"] == 15
    for bad in (marks[:-1], marks[:-1] + [marks[0]]):
        with pytest.raises(ValueError):
            results(bad)
    marks[i] = mark(t, t.expected, True, "timeout")
    assert results(marks)["timeouts"] == 1 and results(marks)["overall"]["correct"] == 319
    assert mark(t, "Nonsense", True).answer == "invalid"


def test_controls(observations):
    scores = controls(observations[1])
    assert set(scores) == set(
        json.loads((ROOT / "configs/phase5m_blueprint.json").read_bytes())["analysis"]["shortcuts"]
    )
    assert max(s["raw_sixes"] for s in scores.values()) == 0
    assert scores["always_unknown"]["correct"] == 48
    assert scores["stale"]["per_16"]["fixed_library/rule"] == 0
    for key in ("question_blind", "length_only"):
        rates = scores[key]["per_16"]
        assert rates["fixed_library/search"] + rates["fixed_library/goal"] <= 16


def test_free_first_and_no_ranking_credit():
    w = next(worlds())
    t = trial(w, "fixed_library", "search")
    events = []

    class Reader:
        def respond(self, prompt, manager, read, max_ids):
            events.append("free")
            assert max_ids == 16 and t.key not in prompt and "paper/" not in prompt
            return "", []

        def rank(self, prompt, manager, read, options):
            events.append("rank")
            return [int(x == t.expected) for x in options]

    r = capture(t, Words(), Reader(), None, "cpu")
    assert events == ["free", "rank"] and r["ranked"] == t.expected
    assert not mark(t, r["raw"], True).qualified


def test_pinned_resume_and_no_overwrite(tmp_path):
    meta = dict(engine="reference")
    publish(tmp_path / "identity.json", meta)
    target = tmp_path / "responses"
    target.mkdir()
    row = dict(key=panel()[0].key, raw="unknown")
    publish(target / "000.json", row)
    pin = log_hash(tmp_path)
    assert read_prefix(tmp_path, meta, pin) == [row] and log_hash(tmp_path) == pin
    with pytest.raises(FileExistsError):
        publish(target / "000.json", row)
    with pytest.raises(ValueError):
        read_prefix(tmp_path, {}, pin)
    publish(target / "002.json", row)
    for bad in (pin, log_hash(tmp_path), None):
        with pytest.raises(ValueError):
            read_prefix(tmp_path, meta, bad)


def test_overlap_checks_word_boundaries_and_lexical_matches():
    from benchmark_v2.overlap import screen, words

    units = {words("Blue chair has five legs."), words("Small box.")}
    s = screen(["BLUE chair has five legs!", "one Small Box"], units)
    assert s["exact_public_units"] == 1 and s["common_five_word_spans"] == 1
    assert screen(["blue chair", "has five legs"], units)["common_five_word_spans"] == 0
