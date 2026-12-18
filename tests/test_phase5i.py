"""Synthetic tests for the 5I admission, monitor and promotion boundaries."""

import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dev_slm.data import forward_replay as replay
from dev_slm.data.phase5b import reuse
from dev_slm.data.validation import Population
from dev_slm.eval.development_review import retest
from dev_slm.train import telemetry
from dev_slm.train.development import (
    SKILLS,
    apply_review,
    count,
    digest,
    flagged,
    initial,
    restore,
    retention_total,
    ticket,
)


class Tiny:
    reg_ids = (3, 4, 5, 6)
    eos_id = 1
    pad_id = 0

    @staticmethod
    def encode(text):
        return list(text.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


def inventory():
    groups = []
    units = []
    edges = iter(list(replay.EDGES.items())[::2])
    for suite in sorted(replay.SUITES):
        for i, split in enumerate(("train", "validation")):
            text, chain = next(edges) if suite == "entailment" else (f"{suite} example {i} .", None)
            ids = Tiny.encode(text)
            shared = dict(
                text=text,
                chain=chain,
                family=chain or text,
                split=split,
                sha256=replay.text_hash(text),
                n=len(ids),
                suite=suite,
            )
            groups.append(dict(**shared, original=[6 + i], ids=ids))
            units.append(dict(**shared, id=6 + i, use="forward_only"))
    return groups, dict(schema=replay.INPUT_SCHEMA, field="word_prediction_corpus", revision=replay.ORIGIN, units=units)


def check(groups, obj):
    raw = json.dumps(obj).encode()
    replay.verify_units(groups, Tiny, raw, hashlib.sha256(raw).hexdigest())


def test_pinned_units_and_quarantine(tmp_path):
    groups, data = inventory()
    check(groups, data)
    with pytest.raises(ValueError, match="digest"):
        replay.verify_units(groups, Tiny, b"{}", "bad")
    with pytest.raises(ValueError, match="inventory"):
        reuse(tmp_path, tmp_path / "out", None, None)
    assert not (tmp_path / "out").exists()
    for update in (dict(id=0), dict(split="validation"), dict(use="other"), dict(sha256="bad"), dict(family="other")):
        changed = copy.deepcopy(data)
        changed["units"][0].update(update)
        with pytest.raises(ValueError):
            check(groups, changed)
    for change in ("repeat", "missing", "field", "revision"):
        changed = copy.deepcopy(data)
        if change == "repeat":
            changed["units"].append(changed["units"][0])
        elif change == "missing":
            changed["units"].pop()
        else:
            changed[change] = "unverified"
        with pytest.raises(ValueError):
            check(groups, changed)


def test_directed_adjacent_edges_only():
    assert len(replay.EDGES) == 122
    for edge, chain in replay.EDGES.items():
        replay.check_text("entailment", chain, edge)
    for text in (
        "wolf is smaller than bear .",
        "bear is bigger than fox .",
        "whale is bigger than elephant . elephant is smaller than whale .",
        "bear is bigger than wolf . wolf is bigger than fox .",
    ):
        with pytest.raises(ValueError):
            replay.check_text("entailment", "size_predator", text)
    with pytest.raises(ValueError):
        replay.check_text("reading", None, "bear is bigger than wolf .")


def test_renamed_group_and_split():
    rows, data = inventory()
    item = dict(rows[2], original=[300], family="renamed")
    with pytest.raises(ValueError):
        check(rows + [item], data)
    rows[3]["family"] = rows[2]["family"]
    with pytest.raises(ValueError):
        check(rows, data)


def test_replay_slot_budget():
    rows = [dict(split="train", suite="vp", n=510, chain=None) for _ in range(2)]
    slots = [i * 50 for i in range(1, 1954)]
    plan, a = replay.pack(rows, slots)
    assert a["range"] == [1953, 1953] and all(w["used"] == 1020 for w in plan)
    with pytest.raises(ValueError, match="cap"):
        replay.pack(rows, [49, *slots[1:]])
    with pytest.raises(ValueError, match="shortfall"):
        replay.pack(rows[:1], slots)


def test_independent_masks_and_order():
    ids = (16,) * 129
    x = np.array([[*ids[:96], 3, 4, 5, 6, *ids[96:], *([0] * 891)]])
    y = np.array([[*ids[1:96], -100, -100, -100, -100, *ids[96:], 1, *([-100] * 891)]])
    batch = SimpleNamespace(input_ids=x, ntp_labels=y, mode="causal_ntp", prefix_len=None)
    ref = Population(Tiny)
    ref.observe("A", ids)
    ref.observe("B", ids)
    for keys in (("A", "B"), ("B", "A"), ("A", "A")):
        pop = Population(Tiny)
        for key in keys:
            pop.observe(key, ids, batch)
        assert pop.targets == 258 and (pop.result() == ref.result()) == (keys == ("A", "B"))
    for a, b in ((x, 9), (y, 95), (y, 132)):
        old = int(a[0, b])
        a[0, b] = 42
        with pytest.raises(ValueError, match="mask drift"):
            Population(Tiny).observe("A", ids, batch)
        a[0, b] = old


def test_monitor_rejected_before_append(tmp_path):
    state = initial()
    state.update(update=31, journal_cursor=30)
    expected = dict(targets=555242, ordered="sentinel")
    for n, identity in ((561, digest(expected)), (555242, "wrong"), (555242, None)):
        m = dict(validation_targets=n, monitor=identity)
        with pytest.raises(ValueError, match="population"):
            telemetry.commit(
                tmp_path,
                state,
                "live",
                m,
                counters=dict(update=31, contract="fixture"),
                reductions=([9, 8, 7, 6], dict.fromkeys(telemetry.SOURCES, 1)),
                monitor=expected,
            )
    assert not (tmp_path / "events.jsonl").exists()


def test_validation_replay_guard(tmp_path):
    from test_phase5h import fixture

    from dev_slm.train import development_runtime as rt

    state, runtime, counters = fixture(tmp_path, 31)
    with pytest.raises(ValueError, match="population"):
        rt.save(tmp_path, state, runtime, dict(approval="fixture", monitor=dict(targets=555242)), "fixture", counters)
    assert json.loads((tmp_path / "latest.json").read_bytes())["update"] == 0
    totals = telemetry.evidence(tmp_path, 31)["totals"]
    base = [30000, 29900, 29800, 29700]
    sources = dict.fromkeys(telemetry.SOURCES, 3000)
    sources["english"] = 6000
    metrics = {k: totals[k] + n for k, n in zip(telemetry.HEADS, base, strict=True)}
    metrics.update({"targets_" + k: totals["targets_" + k] + n for k, n in sources.items()})
    metrics.update(vocabulary_loss=6.5, validation_targets=1, relative_change_pct=0)
    row = dict(update=100, metrics=metrics, ledger=telemetry.ledger({}, base, sources))
    with pytest.raises(ValueError, match="target count drift"):
        telemetry._accumulate(totals.copy(), row)
    metrics["validation_targets"] = 100
    telemetry._accumulate(totals, row)
    assert totals["best"] == 6.5


@pytest.mark.parametrize("bad", [None, [53, 63], [54, 64]])
def test_incomplete_screen_or_expansion(bad):
    data = retest([973, 1024], lambda n, k: bad if k == "screen" else None)
    assert retention_total(count(973, 1024), data)["families"] == 0
    s = initial()
    s["update"] = 100
    s["skills"][0]["passes"] = 1
    s["skills"][5]["baselines"] = [dict(difficulty=0, score=count(973, 1024))]
    results = {SKILLS[0]: dict(families=64, names=[64, 64], wording=[64, 64], baseline=[1024, 1024])}
    apply_review(s, dict(**ticket(s, "x"), results=results, retention={"5/0": data}), "x")
    assert s["skills"][0]["reason"] == "provisional" and s["skills"][0]["passes"] == 1


@pytest.mark.parametrize("baseline", [None, [61, 64], [971, 1023], [973, 1024]])
def test_exact_baseline_before_promotion(baseline):
    s = initial()
    s["update"] = 100
    k = s["skills"][0]
    k["passes"] = 1
    r = dict(families=64, names=[64, 64], wording=[64, 64], baseline=baseline)
    apply_review(s, dict(**ticket(s, "x"), results={"symbols": r}, retention={}), "x")
    k = s["skills"][0]
    if baseline == [973, 1024]:
        assert k["difficulty"] == 1 and k["baselines"][0]["score"] == count(973, 1024)
    else:
        assert k["reason"] == "provisional" and k["passes"] == 1 and k["difficulty"] == 0 and not k["baselines"]


def test_invalid_restored_baseline_and_thresholds():
    s = initial()
    b = dict(difficulty=0, score=count(61, 64))
    s["skills"][0]["baselines"] = [b]
    with pytest.raises(ValueError, match="baseline"):
        restore(s)
    b["score"] = count(973, 1024)
    s["skills"][0]["baselines"].append(b)
    with pytest.raises(ValueError, match="baseline"):
        restore(s)
    assert not flagged([973, 1024], [922, 1024]) and flagged([973, 1024], [921, 1024])


def test_dependency_simulation_only():
    from policy5i import blocks

    gaps = np.zeros((5, 13, 3), int)
    gaps[0, 5, 0] = 52
    gaps[1, 0, 0] = 52
    gaps[2, 5, 0] = 103
    gaps[3, 5, :] = 52
    gaps[4, 5:8, 0] = 52
    a, b = blocks(gaps)
    assert a.all() and b[0, 5:8].all() and not b[0, 2]
    assert b[1].all() and b[2].all() and np.array_equal(b[0], b[3]) and b[4].all()


def test_synthetic_replay_roundtrip_and_schedule_integrity(tmp_path, monkeypatch):
    """Only the test ancestor pins are replaced. Exercise all production validation and packing code."""
    old = tmp_path / "ancestor"
    (old / "replay").mkdir(parents=True)
    groups, data = inventory()
    for r, v in zip(groups, data["units"], strict=True):
        if r["suite"] != "entailment":
            text = r["text"] + " " + "sample " * 23 + "end"
            ids = Tiny.encode(text)
            r.update(text=text, n=len(ids), ids=ids, sha256=replay.text_hash(text))
            v.update(text=text, n=len(ids), sha256=r["sha256"])
    # Add the original prohibited IDs as a single artificial mixed group.
    mixed = dict(suite="entailment", original=sorted(replay.EXCLUDED))
    ref = old / "replay/forward.json"
    ref.write_text(json.dumps(groups + [mixed]))
    monkeypatch.setattr(replay, "LEGACY", hashlib.sha256(ref.read_bytes()).hexdigest())
    monkeypatch.setattr(replay, "QUARANTINED_GROUPS", digest(groups))
    inventory_path = tmp_path / "synthetic.json"
    inventory_path.write_text(json.dumps(data))
    pin = hashlib.sha256(inventory_path.read_bytes()).hexdigest()
    (tmp_path / "schedule.jsonl").write_text(
        "".join(json.dumps(dict(id=50 * i, source="replay")) + "\n" for i in range(1, 1954))
    )
    replay.build_replay(old, tmp_path, Tiny, inventory_path, pin)
    result = replay.verify_replay(tmp_path, Tiny, pin)
    assert result["eligible"] == 6 and result["reserved"] == 6
    folder = tmp_path / "replay"
    for key in ("schedule", "exposure", "forward"):
        f = folder / f"{key}.json"
        before = f.read_bytes()
        altered = json.loads(before)
        if key == "exposure":
            altered["eligible"] += 1
        elif key == "schedule":
            altered[0]["records"][0] = 1
        else:
            altered[0]["ids"][0] += 1
        f.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            replay.verify_replay(tmp_path, Tiny, pin)
        f.write_bytes(before)
