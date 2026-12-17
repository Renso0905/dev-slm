"""Synthetic admission and review-only boundary checks. No external source access."""

import json

import pytest
from test_phase5i import Tiny, inventory

from dev_slm.data import corpus
from dev_slm.data import replay5j as review
from dev_slm.data.forward_replay import ORIGIN, text_hash
from dev_slm.train.development import digest


def test_candidate_cannot_be_authorized(tmp_path):
    release = dict(schema=review.REVIEW, parent=review.PARENT, review="candidate", training=False)
    (tmp_path / "manifest.json").write_text(json.dumps(release))
    with pytest.raises(PermissionError, match="Review-only"):
        corpus.PackedCorpus(tmp_path, Tiny, approval_sha256="0" * 64)
    obj = object.__new__(corpus.PackedCorpus)
    obj.approval = "fake"
    obj.review_only = True
    with pytest.raises(PermissionError):
        obj.identity()
    for override in (dict(parent="unknown"), dict(training=True), dict(review="approved")):
        with pytest.raises(ValueError, match="review-only"):
            corpus.verify_inventory(tmp_path, Tiny, release | override)
    with pytest.raises(ValueError, match="non-replay"):
        review.inherited({"schedule.jsonl": "changed"})


def test_audit_pin_and_unverified_inputs(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        review.pinned(path, review.TRACE)
    with pytest.raises(ValueError, match="subset"):
        review.artifacts(dict(units=[]), Tiny, [])
    groups, data = inventory()
    unit = data["units"][0]
    g = {k: v for k, v in groups[0].items() if k not in ("text", "ids")}
    request = dict(groups=[g])
    t = dict(g, group=0, result="matched")
    e = dict(unit, group=0, group_result="matched", result="direct")
    projection = dict(field="word_prediction_corpus", training_authorized=False, revision=ORIGIN, records=[unit])
    for changed, msg in (
        (dict(result="withheld"), "Unverified"),
        (dict(group=1), "Unverified"),
        (dict(sha256="bad"), "Unverified"),
    ):
        with pytest.raises(ValueError, match=msg):
            review.selected(request, dict(groups=[t], units=[e | changed]), projection, Tiny)
    with pytest.raises(ValueError, match="Incomplete"):
        review.selected(
            request, dict(groups=[dict(t, result="withheld")], units=[]), dict(projection, records=[]), Tiny
        )
    with pytest.raises(ValueError, match="reconstruction"):
        review.selected(dict(groups=[dict(g, n=g["n"] + 1)]), dict(groups=[t], units=[e]), projection, Tiny)


def test_duplicate_and_family_controls():
    groups, data = inventory()
    for i, v in enumerate(data["units"]):
        v["group"] = i
    assert review.reconstruct(data, Tiny) == groups
    units = data["units"]
    with pytest.raises(ValueError, match="Duplicate"):
        review.reconstruct(dict(units=units + [dict(units[-1], id=64)]), Tiny)
    with pytest.raises(ValueError, match="Mixed"):
        review.reconstruct(dict(units=[units[0], dict(units[1], group=0)]), Tiny)
    with pytest.raises(ValueError, match="Invalid replay"):
        review.reconstruct(dict(units=[*units[:-1], dict(units[-1], family=units[-2]["family"])]), Tiny)


def test_review_schedule_and_inventory_integrity(tmp_path, monkeypatch):
    _, data = inventory()
    for i, v in enumerate(data["units"]):
        v["group"] = i
        if not v["chain"]:
            text = v["text"] + " sample" * 20
            v.update(text=text, sha256=text_hash(text), n=len(Tiny.encode(text)))
    rows = review.reconstruct(data, Tiny)
    slots = list(range(50, 97651, 50))
    plan, report = review.pack(rows, slots)
    for k, v in (("SUBSET", data), ("GROUPS", rows), ("SCHEDULE", plan)):
        monkeypatch.setattr(review, k, digest(v))
    folder = tmp_path / "replay"
    folder.mkdir()
    (tmp_path / "schedule.jsonl").write_text("".join(json.dumps(dict(id=i, source="replay")) + "\n" for i in slots))
    for name, value in dict(units=data, forward=rows, schedule=plan, exposure=report).items():
        (folder / f"{name}.json").write_text(json.dumps(value))
    pin = review.sha(folder / "units.json")
    assert review.verify_review(tmp_path, Tiny, pin) == report
    for name in ("forward", "schedule", "exposure", "units"):
        f = folder / f"{name}.json"
        raw = f.read_bytes()
        f.write_text("{}")
        with pytest.raises(ValueError, match="drift|subset"):
            review.verify_review(tmp_path, Tiny, review.sha(folder / "units.json"))
        f.write_bytes(raw)
