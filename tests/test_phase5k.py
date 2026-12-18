"""Phase 5K design contracts and synthetic measurements. No model or training."""

import json
from copy import deepcopy

import pytest

from dev_slm.data.worlds import DOMAINS, WorldGenerator
from dev_slm.eval.transfer_metrics import SHORTCUTS, summarize
from dev_slm.eval.world_probes import probes
from dev_slm.train import development as dev
from dev_slm.train import telemetry
from tools import learning5k as learn
from tools import phase5k as design


@pytest.fixture
def spec():
    return json.loads(design.SPEC.read_bytes())


def test_design_matches_controller_and_published_map(spec):
    report = json.loads(design.REPORT.read_bytes())
    assert design.contract(spec) == report["pins"]
    assert report["phase6"] == "hold" and report["trained_results"] is None
    assert design.render(spec, report) == design.MAP.read_text(encoding="utf8")
    assert design.pinned(design.BASE, design.BASE_SHA)["pins"]["manifest"] == report["manifest"]
    assert (report["scripted_cells"], report["scripted_trials"], report["lesson_pairs"]) == (39, 55296, 2496)
    assert set(report["synthetic_windows"]) == set(design.CASES)
    for name, rows in report["synthetic_windows"].items():
        assert set(rows) == set(dev.SKILLS)
        assert all(len(row) == 3 and all(type(n) is int and n >= 0 for n in row) for row in rows.values())
        assert sum(map(sum, rows.values())) == 61528
        if name == "pass":
            assert all(min(row) > 0 for row in rows.values())
        if name in ("none", "stalled"):
            assert all(row[2] == 0 for row in rows.values())


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s.update(phase6="go"),
        lambda s: s["external_information"].update(weights="adapted"),
        lambda s: s["external_information"]["conditions"].pop(),
        lambda s: s["external_information"]["conditions"][5].update(behavior="preserve"),
        lambda s: s["external_information"]["policies"].pop(),
        lambda s: s["skills"].pop(),
        lambda s: s["skills"][0].update(requires=["acquisition"]),
        lambda s: s["skills"][3].update(sources=["replay"]),
        lambda s: s["skills"][7].update(contrast=""),
        lambda s: s["skills"][11]["levels"].pop(),
        lambda s: s["facets"].pop(2),
        lambda s: s["facets"][1].update(limit=""),
        lambda s: s["mastery"].update(scope="local"),
        lambda s: s["evaluation"].update(goals=1),
        lambda s: s["acquisition"].update(identifiable_from=1),
        lambda s: s["pilot"].update(trajectories=3),
    ],
)
def test_drift_rejected(spec, change):
    change(spec)
    with pytest.raises(ValueError):
        design.contract(spec)


def test_bad_evidence(tmp_path):
    path = tmp_path / "data.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        design.pinned(path, "a" * 64)
    scenario = dict(positions=100007936, reads=dev.MEM, sources=list(dev.Pilot().sources.values()), cells={})
    with pytest.raises(ValueError, match="Incomplete"):
        design.exposure(scenario)
    scenario["cells"] = {"1/replay/2/0/causal_ntp/1/emerging": 4}
    with pytest.raises(ValueError, match="Invalid"):
        design.exposure(scenario)


@pytest.fixture(scope="module")
def battery():
    # Exercise the real development probe names and aggregation with synthetic successes.
    gen = WorldGenerator(1701, "development")
    rows = []
    for domain, desc in enumerate(DOMAINS["development"]):
        for i in range(16):
            for p in probes(gen, domain, i):
                ok = (p.family, p.variant) != ("primary", "original")
                rows.append(
                    dict(
                        domain=desc.noun,
                        world=i,
                        family=p.family,
                        variant=p.variant,
                        correct=ok,
                        rank_correct=None,
                        expected=p.expected,
                        action=p.expected if ok else None,
                        support_ever=True,
                        support_at_decision=True,
                        answer_ids=1,
                        shortcuts=dict.fromkeys(SHORTCUTS, False),
                        search_calls=0,
                        source_ids=0,
                        repeated_ids=0,
                        index_seconds=0,
                        seconds=0,
                        index_bytes=0,
                    )
                )
    return summarize(rows)


def test_separate_search_revision_and_identifiability(spec, battery):
    out = learn.panel(battery, spec)
    assert out["joint"] == 0 and out["complete"]["goal_use"] == 1
    assert out["retrieval"]["supplied_minus_normal_pp"] == 100
    assert out["contrasts"]["information_access"]["primary/original"] == 0
    assert out["revision_pairs"]["binding"] == 0
    for domain in out["acquisition"].values():
        assert domain["legacy"] == 1 and domain["identifiable_sustained_80"] == 2
        assert domain["both_correct"][2] == 16


def test_sustained_and_censored(spec, battery):
    r = deepcopy(battery["acquisition"]["lock"])
    r["accuracy"]["4"] = 25 / 32
    r["complete"]["4"] = 9 / 16
    r.update(sustained_80=8, criterion_identifiable=True)
    assert learn.acquisition(r, spec)["identifiable_sustained_80"] == 8
    r["accuracy"]["16"] = 0.5
    r["complete"]["16"] = 0
    r.update(sustained_80="over 16", criterion_identifiable=None)
    assert learn.acquisition(r, spec)["identifiable_sustained_80"] is None
    r["complete"]["16"] = 0.75
    with pytest.raises(ValueError, match="Impossible"):
        learn.acquisition(r, spec)


def test_incomplete_or_mixed_battery(spec, battery):
    for key, value in (("worlds", 512), ("metric_version", "5h.1"), ("joint_decisions", 256)):
        with pytest.raises(ValueError):
            learn.panel(dict(battery, **{key: value}), spec)
    row = deepcopy(battery["acquisition"]["lock"])
    row["detail"]["1"]["identifiable"] = True
    with pytest.raises(ValueError):
        learn.acquisition(row, spec)
    del row["detail"]["1"]
    with pytest.raises(ValueError):
        learn.acquisition(row, spec)


def test_bound_trajectory(tmp_path, battery):
    # Fabricate only journal metadata in a temporary directory. No runtime or optimizer.
    reviews = tmp_path / "reviews"
    reviews.mkdir()
    with (tmp_path / "events.jsonl").open("wb") as f:
        for i in range(1, dev.ENDS[-1] + 1):
            m = dict.fromkeys(telemetry.HEADS, i)
            m.update({"targets_" + s: i if s == "english" else 0 for s in dev.SOURCES})
            if i in dev.SAVES:
                m.update(vocabulary_loss=1, validation_targets=15, relative_change_pct=0, monitor="fixture")
            event = dict(
                schema=dev.SCHEMA,
                mode="live",
                update=i,
                controller="fixture",
                metrics=m,
                ledger=dict(heads=[1] * 4, sources=[1] + [0] * 8, counters="fixture"),
            )
            line = json.dumps(event)
            f.write((line + "\n").encode())
            if i in dev.REVIEWS:
                (reviews / f"{i}.json").write_text(line)
            if i in dev.ENDS:
                (reviews / f"battery-{i}.json").write_text(json.dumps(battery))
    chain = telemetry.evidence(tmp_path, dev.ENDS[-1])["chain"]
    out = learn.trajectory(tmp_path, chain)
    assert list(out["panels"]) == dev.ENDS and out["learned_navigation"] is None
    assert out["joint_change_pp"] == out["both_orders_change_pp"] == 0
    (reviews / "battery-763.json").write_text("{}")
    with pytest.raises(ValueError, match="journal"):
        learn.trajectory(tmp_path, chain)
