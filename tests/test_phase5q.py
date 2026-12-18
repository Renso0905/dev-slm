"""Offline checks for the 5Q allocation contract. No dataset or model needed."""

import json
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from curriculum5q.allocation import Allocation, Cursor, spec
from curriculum5q.build import account
from curriculum5q.delivery import Curriculum, attach, local_segments, replacement
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope
from dev_slm.train.development import Pilot, digest, initial, plan_update

TOK = SimpleNamespace(reg_ids=(3, 4, 5, 6), pad_id=0, eos_id=2)


def fake():
    a = Allocation.__new__(Allocation)
    a.fingerprint = "candidate"
    a.pools = defaultdict(list)
    a.catalog = {}
    for i in range(12):
        k = f"family-{i}"
        level = int(i > 8)
        book = i == 0
        a.pools[0, level, book].append((400 if book else 250, k))
        a.catalog[k] = dict(skill=0, level=level)
    return a


def test_allocation_hold_and_frozen_totals():
    cfg = spec()
    assert cfg["review_only"] and not cfg["training_authorized"] and cfg["phase6"] == "hold"
    sources = cfg["delivered_windows"].copy()
    assert sum(sources.values()) * 1024 == 100007936
    assert sources["replay"] == 977
    sources["replay"] += sources.pop("workshop")
    assert sources == Pilot().sources


@pytest.mark.parametrize("book,expected", [(True, 3), (False, 4)])
def test_anchor_tracks_delivered_level_and_excludes_siblings(book, expected):
    a = fake()
    anchor = dict(id=83, source="naming", skill=0, difficulty=0, requested=1)
    slot = dict(memory=book)
    picks = a.choose([anchor], slot, ())
    assert picks == a.choose([anchor], slot, ()) and len(picks) == expected
    assert ("family-0" in dict(picks)) == book
    assert all(n == 83 and a.catalog[k]["level"] == 0 for k, n in picks)
    if book:
        with pytest.raises(ValueError, match="Exhausted"):
            a.choose([anchor], slot, tuple(dict(picks)))
    else:
        assert not (set(dict(picks)) & set(dict(a.choose([anchor], slot, tuple(dict(picks))))))
    with pytest.raises(ValueError, match="Bad anchor"):
        a.choose([dict(anchor, source="actions")], slot, ())


def test_slot_guard_and_boundary():
    a = fake()
    plan = plan_update(initial())
    a.slots = {w["id"]: w.copy() for w in plan["windows"]}
    assert a.route(plan, Cursor()) == (Cursor(1), {})
    with pytest.raises(ValueError, match="boundary"):
        a.route(plan, Cursor(1))
    plan["windows"][0]["memory"] = not plan["windows"][0]["memory"]
    with pytest.raises(ValueError, match="Slot drift"):
        a.route(plan, Cursor())
    with pytest.raises(ValueError, match="override"):
        replacement(a, dict(id=5, skill=0, source="naming"), {}, TOK)


def test_snapshot_binds_state_allocation_and_history():
    c = Curriculum.__new__(Curriculum)
    c.allocation = fake()
    state = initial()
    data, pin = c.snapshot(state, Cursor())
    assert c.resume(state, json.loads(json.dumps(data)), pin) == Cursor()
    with pytest.raises(PermissionError):
        c.identity()
    with pytest.raises(ValueError, match="Mismatched"):
        c.resume(state, dict(data, controller="other"), pin)
    c.allocation.fingerprint = "changed"
    with pytest.raises(ValueError, match="Mismatched"):
        c.resume(state, data, pin)
    for used in (("unknown",), ("family-0", "family-0")):
        snap = Cursor(1, used).record()
        with pytest.raises(ValueError, match="history"):
            c.allocation.restore(snap, digest(["changed", snap]))


def row(i, source="workshop"):
    return Observation(Book(Scope(f"test-{i}", "train"), ()), tuple(range(i, i + 200)), source, "causal_ntp", False)


@pytest.mark.parametrize("layout", ["causal_ntp", "prefix_lm"])
def test_mixed_batch_preserves_english_and_resets_workshop(layout):
    main = replace(row(100), layout=layout)
    english = replace(row(400, "english"), segments=((731, 732, 733),), layout=layout)
    batch = collate([english, main], TOK)
    tails = (row(800).ids, row(1100).ids)
    result = attach(batch, 1, main, tails, TOK)
    assert len(result.segments) == 3 and result.segments[0] is batch.segments[0]
    assert result.stats["by_source"]["english"] == batch.stats["by_source"]["english"]
    assert result.stats["by_source"]["workshop"] == batch.stats["by_source"]["workshop"] + 400
    assert result.stats["padding"] == batch.stats["padding"] - 400
    assert result.stats["scored"] == [v + 400 - 2 * i for i, v in enumerate(batch.stats["scored"])]
    for s, ids in zip(result.segments[1:], tails, strict=True):
        assert s.mode == "causal_ntp" and s.ntp_labels[0, -1] == TOK.eos_id
        assert tuple(s.input_ids[0]) == ids
        for i, labels in enumerate(s.mtp_labels[0], 1):
            assert labels[-i - 1] == TOK.eos_id and np.all(labels[-i:] == -100)
    costs = account([200, 200, 200], dict(memory=False, layout=layout))
    single = attach(collate([main], TOK), 0, main, tails, TOK)
    assert [costs[f"head{i}"] for i in range(1, 5)] == single.stats["scored"]
    with pytest.raises(ValueError, match="charge"):
        attach(result, 1, main, tails, TOK)
    with pytest.raises(ValueError, match="Mismatched"):
        attach(batch, 0, main, tails, TOK)
    with pytest.raises(ValueError, match="charge"):
        attach(batch, 1, main, tails * 3, TOK)


@pytest.mark.parametrize("ids", [(16,) * 128, (8192,) * 200, (4,) * 200])
def test_invalid_tail(ids):
    with pytest.raises(ValueError, match="Unsafe"):
        list(local_segments([ids], TOK))


def test_committed_ledger_budget_and_source_drift():
    from curriculum5q.allocation import ROOT
    from curriculum5q.report import REPORT, read, reconcile_loader

    report = read(REPORT)
    cfg = spec()
    assert report["manifest"]["training_authorized"] is False and report["optimizer_steps"] == 0
    assert report["initial"] == cfg["initial_sha256"]
    loader = report["loader"]
    assert loader["sources"] == cfg["delivered_windows"]
    assert report["paths"]["none"]["skills_and_levels"] == 26
    assert report["paths"]["pass"]["skills_and_levels"] == 39
    ledger = report["accounting"]
    baseline = read(ROOT / "reports/unified_2m_phase5j.json")["loader"]
    counts = loader["counts"]
    reconcile_loader(ledger, counts, baseline, loader["sources"])
    changed = dict(
        counts, targets_4_workshop=counts["targets_4_workshop"] + 1, targets_4_replay=counts["targets_4_replay"] - 1
    )
    with pytest.raises(ValueError, match="Source targets"):
        reconcile_loader(ledger, changed, baseline, loader["sources"])


def test_inventory_rejects_changes_and_approval(tmp_path):
    from curriculum5q.allocation import PIN
    from curriculum5q.report import inventory
    from dev_slm.data.development_sources import sha

    files = {}
    for name in ("schedule.jsonl", "scenarios.json", "accounting.json"):
        (tmp_path / name).write_bytes(b"{}")
        files[name] = sha(tmp_path / name)
    record = dict(
        files=files, plan_pin=PIN, training_authorized=False, review_only=True, phase6="hold", optimizer_steps=0
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(record))
    assert inventory(tmp_path) == record
    path.write_text(json.dumps(dict(record, training_authorized=True)))
    with pytest.raises(ValueError, match="scope"):
        inventory(tmp_path)
    path.write_text(json.dumps(record))
    (tmp_path / "schedule.jsonl").write_bytes(b"[]")
    with pytest.raises(ValueError, match="Damaged"):
        inventory(tmp_path)
