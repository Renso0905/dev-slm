"""Public V2 only. Tests use dummy tokens and binary indicators, with no learner or local data."""

from dataclasses import replace

import numpy as np
import pytest

from benchmark5s.analysis import acquisition, design, diagnostics, main_panel
from benchmark5s.capture import spec
from benchmark5s.challenge import boundaries
from benchmark5s.crowd import blind
from benchmark5s.final import contract
from benchmark5s.linked import LinkedLibrary
from benchmark5s.panel import assignment
from benchmark5s.pressure import reason
from benchmark5s.score import NO_PROOF, adjudicate, scores
from benchmark5s.search import Request, WorkingLibrary
from dev_slm.memory.library import Record, Scope


class Dummy:
    pad_id = 0
    _tok = None

    def __init__(self):
        self._tok = self

    def to_str(self):
        return "public-test"

    def encode(self, text):
        return [ord(x) for x in text]


def marks():
    return [adjudicate(t, t.expected, "ok", None if t.variant in NO_PROOF else True) for t, _ in assignment()]


def test_contract():
    base, final = contract()
    assert base == spec() and not final["controller_feedback"]
    assert final["phase6"] == "hold" and not final["training_authorized"] and not final["private_generation"]
    assert final["policy"] == "subject_linked_v1" and final["source_ids"] == 96 and final["calls"] == 4
    assert base["public_panel"]["responses"] == len(assignment()) == 436
    assert base["independent_design"]["public_families_eligible"] == 0
    assert len(design()[0]["controls"]) == 14


@pytest.mark.parametrize("cls", [WorkingLibrary, LinkedLibrary])
def test_scope(cls):
    assert len(boundaries(Dummy(), cls)) == 8


@pytest.mark.parametrize(
    "text",
    [
        "River",
        "Sections: x, X.\nRiver. Hi?\nReply:",
        "Sections: a, b, c, d.\nRiver. Hi?\nReply:",
        "Sections: a.\nSections: b.\nRiver. Hi?\nReply:",
    ],
)
def test_malformed_request(text):
    with pytest.raises(ValueError):
        Request.parse(text)


@pytest.mark.parametrize("cls", [WorkingLibrary, LinkedLibrary])
def test_whole_span_eviction_and_stale_read(cls):
    scope = Scope("fixture")
    prompt = "Sections: first, second.\nRiver. Where is Ned?\nReply:"
    cards = [
        Record("desk", str(i), "semantic", x, "sheet")
        for i, x in enumerate(
            ("River first. Ned chose fox.", "River first. New tax notes.", "River second. Fox lives here.")
        )
    ]
    with cls(Dummy(), prompt) as mgr:
        mgr.publish(scope, cards)
        r = mgr.read(scope, "River. Where is Ned?", budget=56)
        assert len(r.hits) == 2 and len({h.record.text.split(".")[0] for h in r.hits}) == 2
        assert r.tokens <= 56 and all(len(h.ids) == len(h.record.text) for h in r.hits)
        assert len(r.searches) <= 4 and all(len(t["candidates"]) <= 8 and t["tokens"] <= 56 for t in r.searches)
        assert not mgr.read(scope, "River. Where is Ned?", budget=3).hits
        assert not any(
            h.ids == r.hits[0].ids for h in mgr.read(scope, "River. Where is Ned?", exclude=[r.hits[0].ids]).hits
        )
        for extra in (dict(calls=5), dict(budget=97), dict(calls=True), dict(budget=0)):
            with pytest.raises(ValueError):
                mgr.read(scope, "River. Where is Ned?", **extra)
        mgr.publish(scope, [replace(cards[0], text="River first. Nia left.", version=2)])
        with pytest.raises(ValueError):
            mgr.pack(r)


def test_no_record_identity_or_order_shortcut():
    q, prompt, cards, needed = next(blind(0, 1))
    outputs = []
    for i, rows in enumerate((cards, cards[::-1])):
        with LinkedLibrary(Dummy(), prompt) as mgr:
            scope = Scope("catalog")
            mgr.publish(scope, [replace(r, key=f"renamed{i}_{j}") for j, r in enumerate(rows)])
            data = mgr.read(scope, q)
            outputs.append(tuple(h.record.text for h in data.hits))
    assert outputs[0] and outputs[0] == outputs[1] and len(needed) == 3


def test_complete_and_corrupt_denominators():
    data = marks()
    result = scores(data)
    assert result["core"]["primary"] == result["signals_and_anchor"] == result["all_turns"] == 16
    assert result["free"]["correct"] == 436 and result["false_abstentions"] == [0, 356]
    for bad in (data[:-1], data[:-1] + [data[0]], data[::-1]):
        with pytest.raises(ValueError):
            scores(bad)


@pytest.mark.parametrize(
    "variant", ["search", "goal", "rule", "irrelevant", "signal_c", "signal_d", "conflict", "missing"]
)
def test_retrieval_miss_never_disappears(variant):
    data = marks()
    for i, m in enumerate(data):
        t = m.trial
        if t.access == "fixed_library" and t.variant == variant:
            data[i] = adjudicate(t, t.expected, "ok", False)
    s = scores(data)
    assert s["correct_without_support"] == 16 and s["qualified"] == 420 and s["free"]["attempted"] == 436
    assert s["all_turns"] == 0
    if variant.startswith("signal"):
        assert s["signals_and_anchor"] == 0
    elif variant in ("missing", "conflict"):
        assert s["matched"]["all_information_checks"] == 0
    else:
        assert s["core"]["primary"] == 0


def test_missing_supplied_or_missing_proof_audit_is_fatal():
    t = next(t for t, _ in assignment() if t.access == "supplied")
    for flag in (None, False, 1):
        with pytest.raises(ValueError):
            adjudicate(t, t.expected, "ok", flag)
    for status, raw in (("timeout", t.expected), ("ok", t.expected + " or something")):
        assert not adjudicate(t, raw, status, True).qualified


def test_pack_failures_are_distinguished():
    assert reason({"a", "b"}, set(), {"a"}) == "mixed"
    assert reason({"a"}, {"b"}, {"a", "b"}) == "packing_only"
    assert reason({"a"}, {"b"}, {"b"}) == "never_candidates"


def test_acquisition_requires_sustained_both_orders_denominator():
    d = np.ones((4, 32, 6, 2), bool)
    d[:, :, 4, 0] = False
    assert acquisition(d)["pooled"]["sustained"] == 16
    d[:, :, 5, 1] = False
    assert acquisition(d)["pooled"]["sustained"] == "over 16"
    assert acquisition(d)["pooled"]["both_orders"][4] == 0
    with pytest.raises(ValueError):
        diagnostics({"acquisition": d})


def test_no_shortcut_or_cluster_dropped():
    plan, _ = design()
    x = np.ones((4, 16, 8, 2, 6), bool)
    flags = dict(complete=True, oracles_agree=True, scope_clean=True, exposure_clean=True, checkpoint_precommitted=True)
    shortcuts = {k: x[..., 0, :] for k in plan["controls"]}
    bad_ids = np.zeros((4, 16, 8), dtype=int)
    with pytest.raises(ValueError, match="clustered"):
        main_panel(x, x, shortcuts, bad_ids, audit=flags)
    with pytest.raises(ValueError, match="audit"):
        main_panel(x, x, shortcuts, bad_ids, audit=flags | dict(exposure_clean=False))
    with pytest.raises(ValueError, match="controls"):
        main_panel(x, x, {}, bad_ids, audit=flags)
    with pytest.raises(ValueError, match="supplied"):
        main_panel(x, ~x, shortcuts, bad_ids, audit=flags)


def test_calendar_view_preserves_auth_and_does_not_relax_existing_intervals():
    from benchmark5s.limits import calendar_view

    scope = Scope("fiction", session="guest")
    card = Record("desk", "s", "semantic", "Valley first. May Green board.", "paper", access="staff")
    prompt = "Use June records.\nSections: first.\nValley. Where?\nReply:"
    selected, records = calendar_view(scope, prompt, [card])
    assert selected == replace(scope, time=6) and records == [replace(card, start=5, until=6)]
    with pytest.raises(ValueError, match="validity"):
        calendar_view(scope, prompt, [replace(card, start=4)])
    with pytest.raises(ValueError, match="date"):
        calendar_view(replace(scope, time=8), prompt, [card])
    with pytest.raises(ValueError, match="month"):
        calendar_view(scope, prompt, [replace(card, text="Valley first. Green board.")])


def test_repeated_names_respect_calendar_scope():
    from benchmark5s.limits import calendar_view

    prompt = "Use February records.\nSections: arrival.\nVale. Where is Ned?\nReply:"
    cards = [
        Record("desk", m, "semantic", f"Vale arrival. {m} Ned reached {k}.", "paper")
        for m, k in (("January", "Hill"), ("February", "Glen"))
    ]
    scope, records = calendar_view(Scope("public"), prompt, cards)
    with LinkedLibrary(Dummy(), prompt) as mgr:
        mgr.publish(scope, records)
        selection = mgr.read(scope, "Vale. Where is Ned?")
        assert [h.record.key for h in selection.hits] == ["February"]
        assert all("January" not in key for c in selection.searches for key in c["candidates"])


def test_repair_comparison_rejects_unexplained_control_change(monkeypatch):
    from benchmark5s import report

    controls = dict(length_only=dict(core_correct=7, fixed_library=0), stale=dict(core_correct=11))
    source = dict(audit=dict(shortcuts=controls))
    plan = dict(controls=list(controls))
    actual = dict(shortcuts=controls.copy())
    monkeypatch.setattr(report, "controls", lambda entries, tok: actual)
    assert report.compare_controls([], [], source, None, plan)["changed_repair_credit"] == 0
    actual["shortcuts"]["length_only"] = dict(core_correct=8, fixed_library=0)
    with pytest.raises(ValueError, match="Length result"):
        report.compare_controls([], [], source, None, plan)
    actual["shortcuts"]["stale"] = dict(core_correct=12)
    with pytest.raises(ValueError, match="Control drift"):
        report.compare_controls([], [], source, None, plan)
