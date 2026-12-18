"""Held integration invariants. No real data, CUDA, optimizer update or model construction."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from curriculum5q.allocation import Cursor
from dev_slm.train.development import digest, initial, plan_update
from dev_slm.train.scenarios import advance_plan
from training5r.checkpoint import resume
from training5r.feedback import observe_review
from training5r.kernel import accumulate
from training5r.ledger import NAMES, STATS, bind, empty, reduce_row, summary
from training5r.report import REPORT, policy, read, validate_gpu
from training5r.stream import reference

MONITOR = dict(targets=555242, ordered="input", tensors="mask")


def row(u=1):
    counts = dict.fromkeys(NAMES, 0)
    counts.update(english=31, workshop=1)
    targets = dict.fromkeys(NAMES, 0)
    targets.update(english=30860, workshop=1020)
    stats = dict.fromkeys(STATS, 0)
    stats.update(physical=32768, compute_positions=33400, workshop_segments=3)
    return dict(windows=counts, targets=targets, stats=stats, heads=[31880, 31822, 31764, 31706], update=u, width=8)


def test_ten_sources_and_transactional_totals():
    previous = empty()
    result = reduce_row(previous, row(), None, MONITOR)
    assert previous == empty()
    assert len(result["windows"]) == 10 and summary(result)["positions_workshop"] == 1024
    assert summary(result)["targets_workshop"] == 1020 and summary(result)["targets_replay"] == 0
    with pytest.raises(ValueError, match="order"):
        reduce_row(result, row(), None, MONITOR)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("width", 16),
        ("heads", [31879, 31000, 30000, 29000]),
        ("heads", [31880, 31881, 30200, 30100]),
        ("padding", 1),
        ("workshop_segments", 0),
        ("supported", 1),
        ("physical", 32767),
        ("hits", 1),
        ("enabled", False),
    ],
)
def test_reject_malformed_charges(key, bad):
    data = row()
    (data if key in data else data["stats"])[key] = bad
    with pytest.raises(ValueError):
        reduce_row(empty(), data, None, MONITOR)


def test_target_shift_cannot_hide_under_same_total():
    data = row()
    data["targets"].update(replay=1, workshop=1019)
    with pytest.raises(ValueError, match="source"):
        reduce_row(empty(), data, None, MONITOR)
    del data["windows"]["workshop"]
    with pytest.raises(ValueError, match="Incomplete"):
        reduce_row(empty(), data, None, MONITOR)


def test_validation_identity_from_first_event():
    s = dict(empty(), update=30)
    measurement = dict(vocabulary_loss=5.2, monitor=digest(MONITOR), validation_targets=555242)
    totals = reduce_row(s, row(31), measurement, MONITOR)
    assert totals["best"] == 5.2 and totals["observations"] == 1
    for bad in (
        None,
        dict(measurement, validation_targets=1),
        dict(measurement, monitor="other"),
        dict(measurement, vocabulary_loss=float("nan")),
    ):
        with pytest.raises(ValueError):
            reduce_row(s, row(31), bad, MONITOR)
    with pytest.raises(ValueError, match="Unexpected"):
        reduce_row(totals, row(32), measurement, MONITOR)


def test_wrong_family_and_allocation_rejected():
    plan = dict(
        update=1,
        windows=[dict(source="english", memory=False, id=i) for i in range(1, 32)]
        + [dict(source="replay", memory=False, id=32)],
    )
    picks = {32: (("a", 3), ("b", 4), ("c", 5))}
    data = row()
    data.update(
        plan=digest(plan),
        ledger=digest(dict(update=1, delivered=dict(english=31, workshop=1), workshop=picks, replay=[])),
    )
    cursor = Cursor(1, ("a", "b", "c"))
    bind(plan, picks, {}, data, Cursor(), cursor)
    with pytest.raises(ValueError):
        bind(plan, picks, {}, data, Cursor(), Cursor(1, ("b", "c", "a")))
    with pytest.raises(ValueError):
        bind(plan, picks, {}, dict(data, ledger="other"), Cursor(), cursor)


def test_held_real_batches_rejected_before_model_access():
    def batch(i):
        return SimpleNamespace(
            batch=SimpleNamespace(input_ids=range(8), mode="prefix_lm" if i == 0 else "causal_ntp"),
            stats=dict(physical=8192, fixture=i != 3),
        )

    with pytest.raises(PermissionError):
        accumulate(None, [batch(i) for i in range(4)], 8, backward=True)


def test_recovery_checks_pointer_before_deserializing(tmp_path):
    pointer = tmp_path / "latest.json"
    pointer.write_text(json.dumps(dict(update=0, sha256="1" * 64)))
    with pytest.raises(ValueError, match="Untrusted"):
        resume(tmp_path, None, {}, "2" * 64, None)
    (tmp_path / ("1" * 64 + ".pt")).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Damaged"):
        resume(tmp_path, None, {}, "1" * 64, None)


def test_review_uses_measured_denominators():
    state = initial()
    for _ in range(100):
        advance_plan(state, "provisional")
    metrics = observe_review(state)
    assert len(metrics) == 2 and all(not v["eligible"] and v["names"] == [20, 20] for v in metrics.values())
    plan_update(state)
    with pytest.raises(ValueError):
        observe_review(state)


def test_published_report_boundaries():
    cfg = policy()
    report = read(REPORT)
    assert report["real_optimizer_steps"] == 0 and report["disposable_synthetic_steps"] == 7
    assert report["phase6"] == "hold" and not report["training_authorized"]
    assert report["package"] == reference()["package"] and cfg["acceptance"]["new_steps_authorized"] == 0
    assert report["recovery"]["totals"]["windows"] == reference()["loader"]["sources"]
    assert report["gpu"]["strict"]["replay"]["weights"]["exact"]
    assert not report["gpu"]["default"]["replay"]["optimizer"]["exact"]
    assert report["gradients"]["strict"]["changed"] == 0
    assert report["adaptive"]["pass"]["levels"] == [2] * 13
    assert not report["adaptive"]["provisional"]["promotions"]
    assert report["adaptive"]["regression"]["blocked_reviews"] == 31


def test_capacity_evidence_rejects_even_small_strict_drift():
    cfg = policy()
    gpu = deepcopy(read(REPORT)["gpu"]["strict"])
    gpu.update(
        strict=True,
        allocation_headroom=gpu["headroom_bytes"],
        synthetic_steps=3,
        model_steps=0,
        contract=dict(
            initial=cfg["initial_sha256"],
            pilot=cfg["pilot"],
            training_authorized=False,
            phase6="hold",
            kind="synthetic_gpu",
        ),
        free_before=gpu["headroom_bytes"] + max(r["reserved"] for r in gpu["steps"]),
    )
    for i, r in enumerate(gpu["steps"], 1):
        r.update(ordinal=i, physical=32768, targets=31880, positives=8, hits=1, loops=8)
    validate_gpu(gpu, True, cfg)
    gpu["steps"][2]["weights"] = "drift"
    gpu["replay"]["weights"].update(exact=False, max_abs=1e-8)
    with pytest.raises(ValueError, match="Strict recovery"):
        validate_gpu(gpu, True, cfg)
