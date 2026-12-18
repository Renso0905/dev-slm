"""Public fixtures and synthetic family indicators only. No model or private content."""

import ast
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benchmark5o.forms import worlds
from protocol5p import analysis, evidence, pressure, query, report


def spec():
    return evidence.read(evidence.CONFIG)


def blueprint():
    return evidence.read(evidence.ROOT / "configs/phase5m_blueprint.json")


def test_plan_stays_held_and_is_bound():
    s = spec()
    evidence.check_boundary(s)
    report.controls(s, blueprint())
    assert evidence.check_files(evidence.ROOT, s["pins"]) == 10
    assert len(set(s["open_decisions"])) == 13
    assert s["analysis"]["absolute_pass"] is None
    assert s["plan"]["approved_gpu_hours"] is None
    for k, v in (
        ("phase6", "go"),
        ("proposal_only", False),
        ("training_authorized", True),
        ("release_identity", "signed"),
        ("controller_feedback", True),
        ("private_generation", True),
    ):
        with pytest.raises(ValueError):
            evidence.check_boundary(s | {k: v})


def test_no_control_omissions_or_denominator_rescue():
    s = spec()
    for key, value in (
        ("controls", s["analysis"]["controls"][:-1]),
        ("absolute_pass", 0.7),
        ("allow_unfamiliar_claim", True),
        ("selection", "fixed_winner"),
    ):
        x = deepcopy(s)
        x["analysis"][key] = value
        with pytest.raises(ValueError):
            report.controls(x, blueprint())
    s["technical_checks"]["fixed_miss"] = "drop"
    with pytest.raises(ValueError):
        report.controls(s, blueprint())


def test_design_resamples_controls_and_families_together():
    s = analysis.simulate(spec()["analysis"])
    assert s["synthetic_only"] and s["public_intervals"] is None
    assert s["example"]["strongest"]["upper"] > 0.5
    assert s["design"]["pooled_patterns"] == 64 and not s["design"]["full_crossing_per_cell"]


def test_refuse_undersized_or_linked_observations():
    values = np.zeros((4, 16, 8, 17), dtype=bool)
    ids = np.arange(512).reshape(4, 16, 8)
    design = spec()["analysis"]
    for x, k in (
        (values[:, :, :1], ids[:, :, :1]),
        (values, ids // 2),
        (values.astype(float), ids),
        (values[:, :, :, :-1], ids),
    ):
        with pytest.raises(ValueError):
            analysis.paired(x, k, design)
    values[1, 1, 1, 0] = True
    with pytest.raises(ValueError):
        analysis.paired(values, ids, design)


def test_all_success_has_no_policy_or_control_gap():
    values = np.ones((4, 16, 8, 17), dtype=bool)
    ids = np.arange(512).reshape(4, 16, 8)
    result = analysis.paired(values, ids, spec()["analysis"])
    assert result["supported"]["lower"] == 1 and result["raw_gap"]["lower"] == 0
    assert result["supported_minus_supplied"]["upper"] == 0


def test_hash_mismatch_traversal_and_empty_set(tmp_path):
    d = tmp_path / "root"
    d.mkdir()
    f = d / "log"
    f.write_bytes(b"{}")
    pin = evidence.sha(f)
    evidence.check_files(d, {"log": pin})
    (tmp_path / "other").write_bytes(b"{}")
    for table in ({}, {"../other": pin}, {"log": "0" * 64}):
        with pytest.raises(ValueError):
            evidence.check_files(d, table)
    f.write_bytes(b'{"changed":true}')
    with pytest.raises(ValueError):
        evidence.pinned(f, pin)


def test_compute_and_score_counts_do_not_pool_ranking():
    s = spec()
    timing = dict(response_seconds=436, ranking_stage_seconds=192, p95_seconds=2)
    example = {k: dict(timings=dict(end_to_end_ms=dict(median=i))) for i, k in enumerate(("original", "neutral_2048"))}
    c = report.costs(s, blueprint(), timing, dict(by_condition=example))
    assert c["core_turns"] == 13952 and c["automated_total"] == 21120 and c["ranking_diagnostics"] == 6144
    assert c["total_hours"] == (21120 + 6144) / 3600 and c["approved_hours"] is None
    s["plan"]["extra_per_family"] = 5
    with pytest.raises(ValueError):
        report.costs(s, blueprint(), timing, dict(by_condition=example))


def test_competing_notices_keep_target_assignment():
    for w in worlds():
        a = pressure.make_case(w, "search", "topic_first")
        b = pressure.make_case(w, "search", "topic_last")
        assert len(a.cards) == len(b.cards)
        assert a.cards[:12] == b.cards[-12:] and a.cards[12:] == b.cards[:-12]
        assert replace(a, cards=b.cards) == b
        assert all(c.uid not in a.required and c.text.startswith(w.title + " archive.") for c in a.cards[:12])
    with pytest.raises(ValueError):
        pressure.make_case(w, "search", "unregistered")


def test_incomplete_probes_rejected():
    for module, f in ((pressure, lambda d: pressure.summarize(d)), (query, lambda d: query.summarize(d, {}))):
        with pytest.raises(ValueError):
            f(
                dict(
                    source=evidence.sha(Path(module.__file__)),
                    schema="public-catalog-pressure.1",
                    measurements={},
                    rows=[],
                )
            )


def test_timing_does_not_disguise_ranking_change():
    r = dict(read_ms=1, end_to_end_ms=10, ranking="one", supported=True)

    def semantics(**kwargs):
        return report.repeatable({"measurements": {"original": [r | kwargs]}})

    assert semantics() == semantics(read_ms=99)
    assert semantics() != semantics(ranking="two")
    assert semantics() != semantics(supported=False)


def test_offline_guard():
    for p in (evidence.ROOT / "protocol5p").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("entailment_lab")
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("entailment_lab") for a in node.names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in ("step", "backward", "reserve", "launch")


def test_diagnosis_separates_never_found_and_dropped_records():
    from diagnose5p import classify

    needs = {"a", "b"}
    assert classify(needs, ["b", "a"], needs) == "complete"
    assert classify(needs, ["a"], needs) == "packing_only"
    assert classify(needs, ["a"], {"a"}) == "never_candidates"
    assert classify(needs, [], {"a"}) == "mixed"
