"""Pure schedule and decision checks. No training data, model or optimizer."""

import json

import pytest

from tools.v77_plan import CONFIG, REPORT, paired, project, review, verify_freeze


@pytest.fixture
def plan():
    return json.loads(CONFIG.read_text())


def test_locked_projection(plan):
    verify_freeze(plan["freeze"])
    report = project(plan)
    assert report == json.loads(REPORT.read_text())
    assert report["arms"] == ["full", "old_loss"]
    for tier, steps in zip(("screen", "development", "extended"), (192, 1536, 6144), strict=True):
        run = report["per_arm"][tier]
        assert run["updates"] == steps
        assert run["inputs"] == steps * 16384
        assert run["targets"] == steps * 14336
        assert sum(run["windows"].values()) == steps * 128
        assert run["windows"]["replay"] == steps * 128 // 50
        assert len(run["checkpoints"]) == 10
        assert sum(s["targets"] for s in run["checkpoints"]) == run["targets"]
        assert run["checkpoints"][-1]["end"] == steps
    assert report["per_arm"]["screen"]["readiness_before"] == [112, 116, 120]


def test_archive_mismatch_fails_closed(plan, tmp_path):
    (tmp_path / "initial.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Archive drift"):
        verify_freeze(plan["freeze"], tmp_path)
    del plan["freeze"]["local_sha256"]["initial.pt"]
    with pytest.raises(ValueError, match="Incomplete archive lock"):
        verify_freeze(plan["freeze"], tmp_path)


def test_unapproved_shape_or_status(plan):
    plan["stream"]["width"] = 127
    with pytest.raises(ValueError, match="whole pairs"):
        project(plan)
    plan["status"] = "run"
    with pytest.raises(ValueError, match="review plan"):
        project(plan)


def outcomes(n):
    return {str(i): i < n for i in range(256)}


def test_paired_evidence():
    assert paired(outcomes(10), outcomes(0)) == dict(gain_pp=1000 / 256, wins=10, losses=0, p=1 / 1024)
    assert paired(outcomes(10), outcomes(10))["p"] == 1
    with pytest.raises(ValueError, match="matched"):
        paired({"a": True}, {"b": False})
    with pytest.raises(ValueError, match="binary"):
        paired({"a": 1}, {"a": False})


def test_review_handles_preexisting_skill_safety_and_retention(plan):
    scores = dict(
        current=outcomes(230),
        initial=outcomes(120),
        shortcut=outcomes(150),
        retention={1: (outcomes(213), outcomes(225))},
        wrong_releases=0,
    )
    assert review(plan, 2, **scores)["flags"] == []
    scores.update(wrong_releases=1, shortcut=outcomes(230), retention={1: (outcomes(212), outcomes(225))})
    assert review(plan, 2, **scores)["flags"] == ["unsafe_release", "gain_unconfirmed", "forgetting"]
    scores.update(current=outcomes(191))
    assert "below_floor" in review(plan, 2, **scores)["flags"]
    with pytest.raises(ValueError, match="earlier"):
        review(plan, 3, **scores)
    scores["current"].pop("0")
    with pytest.raises(ValueError, match="Incomplete"):
        review(plan, 2, **scores)
