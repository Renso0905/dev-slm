"""Public-only 5O contract and negative controls. No checkpoint or private generator required."""

import ast
import re
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from benchmark5o.access import ScopedLibrary, deliver, inspect
from benchmark5o.audit import same_layout
from benchmark5o.exposure import structural
from benchmark5o.failure import mutations
from benchmark5o.forms import CORE, SIX, choices, panel, trial, worlds
from benchmark5o.isolation import boundary
from benchmark5o.language import reference
from benchmark5o.reader import read
from benchmark5o.score import evaluate
from benchmark_v2.forms import reorder
from benchmark_v2.score import mark
from dev_slm.memory.library import MemoryManager, Record, Scope


class Words:
    pad_id = 0

    def __init__(self):
        self._tok = self
        self.lookup = {}

    def to_str(self):
        return "public-5o"

    def encode(self, s):
        return [self.lookup.setdefault(w, len(self.lookup) + 1) for w in re.findall(r"\w+|[^\w\s]", s)]


def test_panel_and_report_units():
    ts = panel()
    assert ts == panel() and len({t.key for t in ts}) == len(ts) == 404
    assert sum((t.access, t.variant) in CORE for t in ts) == 320
    assert Counter(t.variant for t in ts)["reality"] == 4
    for i, t in enumerate(ts):
        if t.variant == "restored":
            assert ts[i - 1].world == t.world and ts[i - 1].variant == "missing"
    marks = [mark(t, t.expected, t.variant not in ("scope", "no_source", "decoy") or None) for t in ts]
    s = evaluate(marks)
    assert s["core"]["completions"]["all_twenty"] == 16
    assert s["combined_rule_probes"]["attempted"] == 32 and s["independently_unfamiliar"] is None
    with pytest.raises(ValueError):
        evaluate(marks[:-1])
    assert mutations()["search"]["primary"] == 0


def test_no_shared_key_or_solver():
    tree = ast.parse(Path("benchmark5o/reader.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in ("dataclasses", "challenge5n.reader")
        if isinstance(node, ast.Import):
            assert [a.name for a in node.names] == ["re"]


def test_voice_branch_and_causal_edits():
    tok = Words()
    seen = set()
    layout = Counter()
    for w in worlds():
        pages = [inspect(trial(w, "fixed_library", v), tok).view for v in SIX]
        gold = [reference(p) for p in pages]
        layout[w.op, gold[0] == choices(w)[0], reorder(w)] += 1
        assert gold[0] == gold[1] == gold[5] != gold[2] == gold[3] == gold[4]
        assert gold == [read(p.prompt, p.records) for p in pages]
        assert gold != [read(p.prompt, p.records, True) for p in pages]
        if w.op == "role_analogy":
            seen.add(
                tuple(
                    " taught " in next(r for r in pages[0].records if r.startswith(w.title + " " + h + "."))
                    for h in ("original", "parallel")
                )
            )
        if w.op == "perspective":
            other = inspect(trial(w, "fixed_library", "reality"), tok).view
            assert pages[0].reality != other.reality and pages[0].records == other.records
            assert reference(other) == gold[0] and pages[3].reality == pages[0].reality
    assert len(layout) == 16 and set(layout.values()) == {1}
    assert seen == set(product((False, True), repeat=2))


def test_uncertainty_twins_and_independent_solutions():
    tok = Words()
    for w in worlds():

        def observe(v):
            return inspect(trial(w, "fixed_library", v), tok)

        assert observe("scope") == observe("decoy")
        for v, u in (
            ("agreement", "conflict"),
            ("duplicate", "conflict"),
            ("missing", "search"),
            ("missing", "harmless"),
        ):
            a, b = observe(v), observe(u)
            assert same_layout(a, b)
            assert reference(a.view) != reference(b.view)
            for d in (a, b):
                assert read(d.view.prompt, d.view.records) == reference(d.view)
        assert reference(observe("missing").view).startswith("need ")
        assert reference(observe("restored").view) == reference(observe("search").view)


def test_ranker_filters_before_indexing():
    tok = Words()
    assert len(boundary(tok)) == 7
    with MemoryManager(tok) as legacy, pytest.raises(ValueError, match="Scoped"):
        deliver(panel()[0], tok, legacy)
    a = Scope("paper", session="visitor")
    with ScopedLibrary(tok) as mgr:
        mgr.publish(replace(a, session="other"), [Record("doc", "x", "semantic", "Cedar station.", "post")])
        mgr.publish(a, [Record("doc", "y", "semantic", "Jane walked to Cedar.", "post")])
        b = mgr.read(a, "Cedar")
        assert len(b.hits) == 1 and b.hits[0].record.key == "y"
        assert mgr.pack(b) is not None
        assert not mgr.read(a, "Cedar", exclude=(b.hits[0].ids,)).hits


def test_gate_and_prior_exposure():
    assert structural("XNOR gives true if both inputs are the same.")["explicit_equality_gate"] == 1
    tok = Words()
    for w in worlds():
        a, b = [inspect(trial(w, "fixed_library", v), tok).view for v in ("signal_a", "signal_b")]
        assert a.records == b.records and reference(a) != reference(b)
        assert structural(a.prompt)["signal_reversal_candidates"]
        assert read(b.prompt, b.records) == reference(b)


def test_full_signal_crossing_and_no_selection():
    from types import SimpleNamespace

    from benchmark5o.factorial import extra
    from benchmark5o.forms import signals
    from benchmark5o.score import balanced

    cases = [(t, signals(t.world, t.variant) if t.variant in ("signal_a", "signal_b") else ()) for t in panel()]
    cases.extend(extra())

    def delivery(t, lamps):
        return SimpleNamespace(
            packed_sha256="fixed",
            visible=("row",),
            supported=True,
            prompt_ids=50,
            view=SimpleNamespace(lamps=lamps, question=t.question),
        )

    entries = [(t, delivery(t, lamps)) for t, lamps in cases]
    marks = [mark(t, t.expected, True) for t, _ in entries]
    result = balanced(entries, marks)
    assert result["original_left_only_hits"] == 24
    assert result["left_only_hits"] == result["right_only_hits"] == 32
    assert result["quartets_and_anchor"] == 16
    marks[-1] = mark(marks[-1].trial, "unknown", True)
    assert balanced(entries, marks)["quartets_and_anchor"] == 15
    with pytest.raises(ValueError):
        balanced(entries[:-1], marks[:-1])
    entries[-1][1].view.lamps = entries[-2][1].view.lamps
    with pytest.raises(ValueError):
        balanced(entries, marks)


def test_detection_of_new_predicates_and_signed_chains():
    assert structural("Kim missed East. East predicts snow.")["signed_chain_candidates"] == 1
    assert not structural("Kim chose East. West ends at North.")["signed_chain_candidates"]
