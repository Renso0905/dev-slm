"""Release adapter tests on generated data. No credentials, hardware, or local training assets."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from curriculum5q.allocation import Cursor
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import digest, initial, plan_update
from readiness5t.census import lengths
from readiness5t.contract import ROOT, code, read
from release5u import driver, policy
from release5u.audit import unique
from release5u.delivery import verify_batch, verify_counts
from release5u.image import inspect, table
from release5u.journal import Position, append, replay, transition
from release5u.report import DENIED, REPORT, check_scope
from training5r.ledger import NAMES, STATS, validate


def test_candidate_and_evidence(held_phase5u):
    packet = read(REPORT)
    cfg = policy.policy()
    check_scope(cfg)
    assert policy.scope() == packet["stack"]
    assert packet["candidate"] == digest(packet["stack"])
    implementation = code(ROOT / "release5u")
    implementation["activation.py"] = code(held_phase5u)["activation.py"]
    assert packet["implementation"] == implementation
    assert packet["policy"] == policy.PIN
    assert packet["simulation"]["totals"]["windows"] == packet["stack"]["windows"]
    assert packet["evidence"]["stream"] == packet["evidence"]["compiled"]
    assert packet["frozen"]["denied"] == dict.fromkeys(DENIED, True)
    assert packet["issued_release"] is packet["independent_review"] is packet["owner_grant"] is None
    assert packet["phase6"] == "hold" and not packet["training_authorized"] and packet["optimizer_steps"] == 0


@pytest.mark.parametrize("action", ["start", "resume", "finalize"])
def test_held_before_data_or_gpu(held_phase5u, monkeypatch, action):
    monkeypatch.setattr(driver, "isolated", lambda: None)
    with pytest.raises(PermissionError, match="hold"):
        driver.dispatch(SimpleNamespace(action=action))
    with pytest.raises(PermissionError, match="hold"):
        driver.compute([None] * 4, None, None, dict(mode="production"), None)
    with pytest.raises(PermissionError, match="hold"):
        driver.stage(None, [None] * 4, None, dict(mode="production"), None)


@pytest.mark.parametrize("key", ["phase6", "training_authorized", "review_sha256", "release_sha256"])
def test_one_change_cannot_activate(held_phase5u, monkeypatch, key):
    cfg = policy.policy()
    cfg[key] = "authorized" if key == "phase6" else True
    monkeypatch.setattr(policy, "policy", lambda: cfg)
    with pytest.raises(PermissionError):
        policy.issued()
    with pytest.raises(ValueError):
        check_scope(cfg)


@pytest.mark.parametrize("cursor,last", [(0, 32), (31, 306), (305, 764), (763, 1527), (1526, 2290), (2289, 3053)])
def test_owner_stops(cursor, last):
    action = "resume" if cursor else "start"
    pin = "test" if cursor else None
    scope = dict(decision="authorize", first=cursor + 1, last=last, resume_sha256=pin)
    with pytest.raises(ValueError):
        policy.bounds(scope, cursor, action, pin)
    policy.bounds(dict(scope, last=last - 1), cursor, action, pin)
    with pytest.raises(ValueError):
        policy.bounds(dict(scope, last=last - 1, first=cursor), cursor, action, pin)


def test_distinct_recovery_and_finalization():
    final = dict(decision="finalize", first=3052, last=3052, resume_sha256="test")
    policy.bounds(final, 3052, "finalize", "test")
    for action, cursor, pin in [("resume", 3051, "test"), ("finalize", 3051, "test"), ("finalize", 3052, "stale")]:
        with pytest.raises(ValueError):
            policy.bounds(final, cursor, action, pin)


def test_old_or_incomplete_decision_rejected():
    cfg = policy.policy()
    with pytest.raises(ValueError):
        policy.decision(cfg, {}, dict(schema="unified-corpus-v11-review"), {})
    manifest = dict(schema="unified-ten-release.1", stack=dict(plan="test"), owner_decisions=cfg["owner_decisions"])
    with pytest.raises(ValueError, match="review"):
        policy.decision(cfg, manifest["stack"], manifest, dict(scope=[]))


def test_no_directory_or_catalog_substitution(tmp_path):
    (tmp_path / "image.json").write_text("{}")
    with pytest.raises(ValueError, match="Untrusted"):
        inspect(tmp_path, "0" * 64)
    (tmp_path / "groups.jsonl").write_text("[1,2]\n[1,3]\n")
    with pytest.raises(ValueError, match="Duplicate"):
        table(tmp_path, "groups")
    with pytest.raises(ValueError, match="Repeated"):
        unique([dict(suite="x", id=1)] * 2)


@pytest.mark.parametrize("layout", ["causal_ntp", "prefix_lm"])
@pytest.mark.parametrize("target", ["input", "ntp", "mtp", "tail", "missing"])
def test_tensor_corruption_even_with_unchanged_counts(layout, target):
    tok = SimpleNamespace(pad_id=0, eos_id=2, reg_ids=(3, 4, 5, 6))
    obs = Observation(
        Book(Scope("fixture", "train"), ()),
        tuple(range(100, 240)),
        "english",
        layout,
        False,
        segments=((99, 98, 40, 41),),
    )
    b = collate([obs], tok)
    verify_batch(b, [(obs, ())], tok)
    if target == "input":
        b.batch.input_ids[0, 97] += 1
    elif target == "ntp":
        b.batch.ntp_labels[0, 100] += 1
    elif target == "mtp":
        b.batch.mtp_labels[0, 2, 102] += 1
    elif target == "tail":
        b.segments[0].ntp_labels[0, -1] += 1
    else:
        b.segments = ()
    with pytest.raises(ValueError):
        verify_batch(b, [(obs, ())], tok)


def example():
    plan = plan_update(initial())
    w = plan["windows"]
    delivered = dict(Counter(x["source"] for x in w))
    counts = dict.fromkeys(NAMES, 0)
    counts.update(delivered)
    targets = dict.fromkeys(NAMES, 0)
    stats = dict.fromkeys(STATS, 0)
    stats.update(physical=32768, compute_positions=32768, enabled=sum(x["memory"] for x in w), padding=32 * 20)
    heads = [0] * 4
    for x in w:
        h = lengths([1000], x["layout"] == "prefix_lm")
        targets[x["source"]] += h[0]
        heads = [a + b for a, b in zip(heads, h, strict=True)]
    row = dict(
        update=1,
        plan=digest(plan),
        ledger=digest(dict(update=1, delivered=delivered, workshop={}, replay=[])),
        width=8,
        stats=stats,
        heads=heads,
        windows=counts,
        targets=targets,
    )
    c = dict(mode="simulation", monitor={})
    health = dict(width=8, loops=plan["loops"], physical=32768, loss=7, targets=heads[0])
    event = dict(
        delivery=dict(row=row, parts=[[1000] for _ in w]),
        weights=rt.TENSORS,
        health=health,
        validation=None,
        battery=None,
        feedback=None,
        previous="",
        contract=digest(c),
    )
    router = SimpleNamespace(retained={}, route=lambda plan, cursor: (Cursor(1), {}))
    return router, c, event


def test_swapped_targets_across_active_sources():
    router, _, event = example()
    row = event["delivery"]["row"]
    row["targets"]["english"] -= 1
    row["targets"]["dialogue"] += 1
    validate(row)
    with pytest.raises(ValueError, match="Source target"):
        verify_counts(row, event["delivery"]["parts"], plan_update(initial()), {}, router)


def test_replay_checks_both_cursors_before_truncation(tmp_path):
    router, c, event = example()
    pos = append(tmp_path, Position(), event, router, c)
    path = tmp_path / "journal.jsonl"
    raw = path.read_bytes() + b'{"torn":'
    path.write_bytes(raw)
    assert replay(tmp_path, pos.record(), router, c).record() == pos.record()
    wrong = deepcopy(pos.record())
    wrong["cursor"]["used"] = ["wrong"]
    with pytest.raises(ValueError):
        replay(tmp_path, wrong, router, c)
    with pytest.raises(ValueError):
        append(tmp_path, Position(), event, router, c)
    assert path.read_bytes() == raw
    path.write_bytes(raw.replace(b'"loss":7', b'"loss":8'))
    with pytest.raises(ValueError):
        replay(tmp_path, pos.record(), router, c)


@pytest.mark.parametrize(
    "bad",
    [
        dict(feedback={}),
        dict(battery={}),
        dict(validation={}),
        dict(previous="other"),
        dict(contract="stale"),
        dict(weights="0" * 64),
        dict(unexpected=True),
    ],
)
def test_bad_event(bad):
    router, c, event = example()
    with pytest.raises(ValueError):
        transition(Position(), dict(event, **bad), router, c)
