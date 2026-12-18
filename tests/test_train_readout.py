"""Local limits, parent identity, restoration and assessment accounting."""

from types import SimpleNamespace

import pytest

import train_readout as tr
from dev_slm.train.development import initial, plan_update
from readout_deployment import APPROVED_STACK


def test_bound_to_reviewed_pilot():
    previous = tr.read(tr.ROOT / "reports/unified_2m_readout.json")["configuration"]
    assert previous["stop"] == 31
    spec = tr.specification(previous)
    assert spec["first"] == 32 and spec["stop"] == 3052 and tr.digest(spec) == APPROVED_STACK
    for key in ("checkpoint", "initial", "source_contract", "image", "continuation", "pilot_driver", "journal"):
        assert tr.digest(dict(spec, **{key: "bad"})) != APPROVED_STACK
    assert tr.policy.issued()["benchmark_feedback"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"minutes": -1},
        {"hours": float("inf")},
        {"minutes": float("nan")},
        {"to": 31},
        {"updates": 0},
        {"updates": -1},
        {"updates": 3022},
        {"hours": 1, "to": 32},
        {"to": 100, "updates": 69},
    ],
)
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        tr.limits(31, **kwargs)


def test_limits(monkeypatch):
    assert tr.limits(31, to=100) == tr.limits(31, updates=69) == (100, None)
    assert tr.limits(100, updates=5) == (105, None)
    assert tr.limits(3051, updates=1) == (3052, None)
    assert tr.limits(95, minutes=30) == tr.limits(95, hours=0.5) == (3052, 1800)
    monkeypatch.setattr(tr, "monotonic", lambda: 5)
    assert tr.can_advance(31, 32, 6)
    assert not tr.can_advance(31, 32, 5)
    assert not tr.can_advance(100, 100, None)
    assert not tr.can_advance(3052, 3052, 2000)


@pytest.mark.parametrize("cursor,last", [(31, 100), (100, 305), (187, 204), (305, 763), (763, 800), (3051, 3052)])
def test_real_request_roundtrip(tmp_path, cursor, last):
    contract = dict(first=32, stop=3052, mode="production", continuation_release=APPROVED_STACK)
    pin = "9" * 64
    grant = dict(tr.request_scope(contract, cursor), decision="authorize", last=last, resume_sha256=pin)
    path = tmp_path / "request.json"
    tr.atomic(path, grant)
    request_hash = tr.sha(path)
    assert grant["first"] == cursor + 1 and grant["trajectory_first"] == contract["first"] == 32
    tr.check_request(path, request_hash, contract, cursor, pin, grant)
    with pytest.raises((PermissionError, ValueError)):
        tr.check_request(path, request_hash, contract, cursor + 1, pin, grant)
    with pytest.raises(ValueError):
        tr.check_request(path, request_hash, contract, cursor, "8" * 64, grant)
    tr.atomic(path, dict(grant, trajectory_first=31))
    with pytest.raises(PermissionError):
        tr.check_request(path, tr.sha(path), contract, cursor, pin, grant)


def test_bridge_is_exact_and_preserves_the_model():
    current = dict(continuation="now", continuation_release=APPROVED_STACK, tensors="same")
    old = dict(current, continuation=tr.LEGACY_DRIVER, continuation_release=tr.LEGACY_STACK)
    assert tr.journal_origin(current, old, 100, tr.STEP100) == old
    assert tr.journal_origin(current, old, 305, "later") == old
    assert tr.journal_origin(current, current, 31, tr.PIN) == current
    for recorded, u, pin in (
        (old, 99, "wrong"),
        (old, 100, "wrong"),
        (dict(old, tensors="different"), 100, tr.STEP100),
    ):
        with pytest.raises(ValueError):
            tr.journal_origin(current, recorded, u, pin)


def test_checkpoint_pin_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "ROOT", tmp_path)
    dest = tmp_path / "runs/test-run"
    monkeypatch.setattr(tr, "DEST", dest)
    head = tr.head()
    assert head == dict(update=31, sha256=tr.PIN)
    dest.mkdir(parents=True)
    tr.atomic(dest / "latest.json", head)
    tr.atomic(tmp_path / "runs/readout-receipt.json", dict(head, update=32))
    with pytest.raises(ValueError, match="pin mismatch"):
        tr.head()
    tr.atomic(tmp_path / "runs/readout-receipt.json", head)
    assert tr.head() == head
    (dest / (tr.PIN + ".pt")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong checkpoint"):
        tr.load_tail(None, None, {}, None, head)


@pytest.mark.parametrize("skill", [0, 1])
def test_diagnostic_counts_complete_families(skill):
    tok = SimpleNamespace(encode=lambda x: x.split())
    address = 11
    gen = tr.WorldGenerator(address, "development")
    replies = []
    for j in range(64):
        group = list(tr.cases(gen, (j + address) % 4, j, skill, 0, tok))
        replies.extend(p.expected for p in group)
        replies.extend(["", *(p.expected for p in group[1:])])
    official = dict(names=[64, 64], wording=[0, 64])
    result = tr.diagnostics(tok, address, skill, replies, official)
    assert result["original"] == dict(correct=256, invalid=0, total=256, families=64)
    assert result["reworded"] == dict(correct=192, invalid=64, total=256, families=0)
    with pytest.raises(ValueError):
        tr.diagnostics(tok, address, skill, replies[:-1], official)
    with pytest.raises(ValueError):
        tr.diagnostics(tok, address, skill, replies, dict(official, names=[1, 64]))


def test_first_review_round_trip(monkeypatch):
    state = initial()
    for _ in range(100):
        plan_update(state)
    from dev_slm_readout.model import scratch

    model = scratch()
    monkeypatch.setattr(tr, "ReviewReader", lambda *a, **k: SimpleNamespace())

    def sample(reader, address, i, d, n):
        reader.replies = [""] * 512
        return dict(names=[0, n], wording=[0, n], difficulty=d, families=n)

    monkeypatch.setattr(tr, "measure", sample)
    review, detail = tr.review(model, SimpleNamespace(encode=lambda x: x.split()), state, lambda: None)
    assert set(detail) == set(review["results"]) == {"symbols", "discrimination"}
    tr.rt.apply_review(state, review, tr.rt._fingerprint(model))
    assert all(s["misses"] == 1 for s in state["skills"][:2])
    assert tr.rt.restore(state)["reviews"][0]["update"] == 100
