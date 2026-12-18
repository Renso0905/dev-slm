"""Portable held review tests. No local evidence, private examples, GPU or model required."""

import sys
from types import SimpleNamespace

import pytest

from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest
from readiness5t import contract
from readiness5t.boundary import matched, strict
from readiness5t.census import lengths
from readiness5t.report import DENIALS, REPORT, compare, verify_boundary
from training5r.ledger import NAMES, STATS, validate


def test_packet_tied_to_the_frozen_tree():
    d = contract.read(REPORT)
    c = contract.binding()
    assert c == d["contract"]
    assert d["pins"] == contract.spec()["pins"]
    code = contract.code(contract.ROOT / "readiness5t")
    assert d["implementation"] == code
    assert digest(dict(contract=c, implementation=code)) == d["candidate_fingerprint"]
    assert d["evidence"]["fingerprint"] == digest([d["candidate_fingerprint"], d["evidence"]["files"]])
    assert d["phase6"] == "hold" and d["training_authorized"] is False and d["optimizer_steps"] == 0
    assert d["live_pilot"] == "blocked" and d["independent_approval"] is d["owner_authorization"] is None
    assert d["release_identity"] is None and not d["integration"]["launch_adapter"]
    assert d["census"]["windows"] == c["windows"] and d["census"]["heads"] == d["recovery"]["totals"]["heads"]
    assert d["frozen"]["denials"] == dict.fromkeys(DENIALS, True)
    with pytest.raises(PermissionError):
        contract.identity()


@pytest.mark.parametrize(
    "key",
    [
        "training_authorized",
        "owner_authorization",
        "independent_approval",
        "reservation",
        "release_identity",
        "private_generation",
        "optimizer_steps",
    ],
)
def test_no_permission_inputs(key):
    with pytest.raises(ValueError, match="held"):
        contract.reconcile(dict(contract.spec(), **{key: True}), *contract.reports())


@pytest.mark.parametrize(
    "case", ["package", "benchmark", "monitor", "allocation", "initial", "release", "labels", "pilot"]
)
def test_cannot_mix_submissions(case):
    p, q, r, s = contract.reports()
    target, key = {
        "package": (r, "package"),
        "benchmark": (s["disposition"], "benchmark_feedback"),
        "monitor": (p["verified"]["monitor"], "ordered"),
        "allocation": (q["loader"]["sources"], "workshop"),
        "initial": (s, "checkpoint"),
        "release": (p, "approved_release"),
        "labels": (r["recovery"]["totals"]["targets"], "workshop"),
        "pilot": (q["manifest"], "pilot"),
    }[case]
    target[key] = "changed"
    with pytest.raises(ValueError):
        contract.reconcile(contract.spec(), p, q, r, s)


def test_runtime_and_isolation_required(monkeypatch):
    monkeypatch.delitem(sys.modules, "entailment_lab", raising=False)
    with pytest.raises(ValueError, match="isolation"):
        contract.isolated()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(ValueError, match="deterministic"):
        strict(contract.read(REPORT)["contract"])


@pytest.mark.parametrize("layout", ["causal_ntp", "prefix_lm"])
@pytest.mark.parametrize("parts", [[129], [1020], [129, 1, 2, 3, 4, 257], [500, 520]])
def test_census_matches_real_collator(layout, parts):
    tok = SimpleNamespace(reg_ids=(3, 4, 5, 6), pad_id=0, eos_id=2)

    def tokens(n):
        return tuple(range(32, 32 + n))

    row = Observation(
        Book(Scope("fixture", "train"), ()),
        tokens(parts[0]),
        "english",
        layout,
        False,
        segments=tuple(map(tokens, parts[1:])),
    )
    assert collate([row], tok).stats["scored"] == lengths(parts, layout == "prefix_lm")


@pytest.mark.parametrize("parts", [[], [128], [129, 0], [1020, 1], [129, True]])
def test_census_rejects_bad_boundaries(parts):
    with pytest.raises(ValueError):
        lengths(parts, False)


def test_same_total_transfer_between_present_sources():
    windows = dict.fromkeys(NAMES, 0)
    windows.update(english=16, dialogue=16)
    targets = dict.fromkeys(NAMES, 0)
    targets.update(english=16000, dialogue=15880)
    stats = dict.fromkeys(STATS, 0)
    stats.update(physical=32768, compute_positions=32768)
    row = dict(update=1, width=8, stats=stats, windows=windows, targets=targets, heads=[31880, 31822, 31764, 31706])
    changed = dict(row, targets=dict(targets, english=15999, dialogue=15881))
    validate(changed)
    matched(row, row)
    with pytest.raises(ValueError, match="trace"):
        matched(changed, row)


def test_missing_or_corrupt_measurements_fail():
    d = contract.read(REPORT)
    c = d["contract"]
    rows = [dict(heads=[1])] * 32
    health = dict(loss=2.0, targets=1, physical=32768, width=8)
    b = dict(d["frozen"], losses=[health] * 31, next_metrics=health)
    verify_boundary(b, c, rows)
    for wrong in (
        dict(denials={}),
        dict(next_identical=False),
        dict(strict=False),
        dict(weights="other"),
        dict(monitor=dict(b["monitor"], validation_targets=1)),
        dict(monitor=dict(b["monitor"], monitor="x")),
        dict(next_metrics=dict(health, loss=float("nan"))),
        dict(losses=[health] * 30),
    ):
        with pytest.raises(ValueError):
            verify_boundary(dict(b, **wrong), c, rows)


def test_replica_distinguishes_timing_from_semantic_changes():
    original = contract.read(REPORT)
    fresh = dict(original, evidence=dict(original["evidence"], elapsed_gpu_seconds=123))
    compare(fresh, original, True)
    with pytest.raises(ValueError):
        compare(fresh, original)
    with pytest.raises(ValueError):
        compare(dict(fresh, training_authorized=True), original, True)
