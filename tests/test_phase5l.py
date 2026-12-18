"""Exercise the 5L observation boundary without opening a learner or an evaluation source."""

import json
import re
from collections import Counter
from dataclasses import replace

import pytest

from tools.budget5l import fit
from tools.experience5l import catalog as build
from tools.experience5l import generator as gen


def test_population_and_reservation():
    counts = Counter()
    names = set()
    for a in gen.catalog():
        assert a.world not in names
        names.add(a.world)
        counts[a.skill, a.level, a.split] += 1
    assert len(names) == 41000
    for i, num in enumerate(gen.FAMILIES):
        assert sum(counts[i, d, "train"] for d in range(3)) == 2 * num
        for d in range(3):
            assert 49 * counts[i, d, "validation"] >= counts[i, d, "train"] > 0


@pytest.mark.parametrize("skill", range(13))
def test_paired_edits_and_public_boundary(skill):
    for level in range(3):
        for index in range(12):
            a = gen.Address(skill, level, index, 0)
            x = gen.generate(a)
            y = gen.generate(replace(a, variant=1))
            assert x == gen.generate(a)
            assert x.text != y.text and x.address.family == y.address.family
            if a.edit == "assignment":
                assert x.scene == y.scene and x.text[: x.evidence_start] == y.text[: y.evidence_start]
                assert {v.uid for v in x.records} == {v.uid for v in y.records}
                assert x.records != y.records
                for e in (x, y):
                    active = next(r for r in e.records if r.key == "place" and r.uid in e.support)
                    decoy = next(r for r in e.records if r.key == "extra" and r.version == active.version)
                    assert active.text.split()[1:-1] == decoy.text.split()[1:-1]
                    name = active.text.split()[-1].rstrip(".")
                    assert name not in e.text[: e.evidence_start] and name in e.text[e.evidence_start :]
                    assert ("desk/guide@1" in e.support) == (e.mode == "follow")
                    if e.mode == "revision":
                        assert "desk/place@1" not in e.support and active.version == 2
            else:
                assert x.records == y.records and x.scene.flip != y.scene.flip
            local = gen.generate(a, False)
            assert not local.support and not local.records
            assert a.family not in x.text and "desk/" not in x.text
            assert "?" not in x.text or x.mode == "conflict"


def test_held_out_reports_cannot_be_materialized():
    e = gen.generate(gen.Address(0, 0, 1, 0, split="validation"))
    assert e.mode == "field_report"
    with pytest.raises(ValueError):
        e.observation(None, "naming", "causal_ntp", False)
    for bad in ("development", "confirmation", "test"):
        with pytest.raises(ValueError):
            gen.Address(0, 0, 1, 0, bad)
    with pytest.raises(ValueError):
        gen.Address(0, 0, 0, False)
    with pytest.raises(ValueError):
        gen.Address(2, 3, 0, 0)
    with pytest.raises(ValueError):
        gen.Address(0, 0, gen.families(0, 0, "train"), 0)
    with pytest.raises(ValueError):
        gen.for_window(dict(id=0), None)
    with pytest.raises(ValueError):
        gen.generate(gen.Address(0, 0, 0, 0)).observation(None, "replay", "prefix_lm", False)


def test_only_individual_observed_operations():
    for d, n in enumerate((8, 4, 2)):
        for i in range(30):
            e = gen.generate(gen.Address(12, d, i, 0))
            steps = re.findall(r"called (\w+) at (\d+)\. The marker stopped at (\d+)\.", e.text)
            assert len(steps) == n
            ops = {k for k, _, _ in steps}
            assert ops == set(e.scene.marks[:2])
            for op in ops:
                trials = [(int(x), int(y)) for k, x, y in steps if k == op]
                assert len({y - x for x, y in trials}) == 1 or len({y / x for x, y in trials}) == 1
            assert len({x for _, x, _ in steps}) == n


def test_composition_excludes_endpoint_and_supports_forks():
    directions = set()
    for i in range(120):
        e = gen.generate(gen.Address(6, 2, i, 0))
        lines = [s for s in e.text.split(".") if "wrote that" in s]
        assert len(lines) in (2, 3)
        tags = list(e.scene.marks)
        if e.scene.flip:
            tags[:2] = reversed(tags[:2])
        for line in lines:
            ends = [tags.index(k) for k in line.split() if k in tags]
            assert len(ends) == 2 and abs(ends[0] - ends[1]) == 1
            directions.add(ends[1] - ends[0])
    assert directions == {-1, 1}


def test_boundary_duplicate_and_near_copy_rejection():
    text = " ".join(f"token{i}" for i in range(80))
    for value, ids in (
        (text.upper(), [1]),
        ("other", list(range(40))),
        ("new", list(range(38))),
        (text + " end", [1, 2, 3]),
    ):
        scan = build.Overlap()
        scan.add(text, list(range(40)), "validation")
        with pytest.raises(ValueError):
            scan.add(value, ids, "train")
    with pytest.raises(ValueError):
        scan.add("x", [7], "validation")


def test_catalog_controls(tmp_path):
    wrong = tmp_path / "tokenizer"
    wrong.write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer"):
        build.inputs(wrong)
    for n in (128, 1021):
        with pytest.raises(ValueError):
            build.targets(n, "causal_ntp")
    assert build.targets(200, "causal_ntp") == [200, 198, 196, 194]
    assert build.targets(200, "prefix_lm") == [105, 104, 103, 102]
    assert build.DESIGN == gen.digest(json.loads(build.SPEC.read_bytes()))
    assert all(gen.sources(i) == s["sources"] for i, s in enumerate(json.loads(build.SPEC.read_bytes())["skills"]))


def test_only_unreserved_local_segments_and_one_per_family():
    rows = [
        dict(family=str(i), split="train", variant=v, token_count=250, book_ids=0) for i in range(12) for v in (0, 1)
    ]
    rows += [dict(r, split="validation") for r in rows] + [dict(r, book_ids=1) for r in rows]
    flat = [r for group in fit(rows, 3) for r in group]
    assert len(flat) == len({r["family"] for r in flat}) == 11
    assert all(r["split"] == "train" and not r["book_ids"] for r in flat)
    with pytest.raises(ValueError):
        list(fit(rows, 4))


def test_revision_has_balanced_history_and_stale_values_are_absent():
    e = gen.generate(gen.Address(0, 0, 2, 0))
    assert e.mode == "revision" and e.address.edit == "assignment"
    assert {r.uid for r in e.records} == {"desk/place@1", "desk/place@2", "desk/extra@1", "desk/extra@2"}
    prefix = e.text[: e.evidence_start]
    for r in e.records:
        assert r.text.split()[0] in prefix
        if r.version == 2:
            assert r.text.split()[-1].rstrip(".") not in prefix
    assert e.support == ("desk/place@2",)
    assert gen.generate(gen.Address(0, 0, 2, 1)).text[: e.evidence_start] == prefix


def test_follow_uses_an_indirect_source():
    e = gen.generate(gen.Address(0, 0, 5, 0))
    assert e.mode == "follow"
    guide = next(r for r in e.records if r.key == "guide")
    place = next(r for r in e.records if r.key == "place")
    assert guide.text.split()[-1].rstrip(".") == place.text.split()[0]
    assert guide.text.split()[0] in e.text[: e.evidence_start]
    assert place.text.split()[0] not in e.text[: e.evidence_start]
    assert place.text.split()[-1].rstrip(".") in e.text[e.evidence_start :]


def test_manifest_verification_fails_on_substitution(tmp_path):
    from dev_slm.data.development_sources import sha
    from tools.check5l import verify_files

    for name in build.FILES:
        (tmp_path / name).write_bytes(b"test")
    manifest = dict(
        training_authorized=False,
        phase6="hold",
        code=build.code(),
        files={name: sha(tmp_path / name) for name in build.FILES},
    )
    path = tmp_path / "manifest.json"
    path.write_bytes(build.line(manifest))
    pin = sha(path)
    assert verify_files(tmp_path, pin) == manifest
    (tmp_path / "train.jsonl").write_bytes(b"altered")
    with pytest.raises(ValueError, match="Candidate mismatch"):
        verify_files(tmp_path, pin)
    with pytest.raises(ValueError, match="Wrong manifest"):
        verify_files(tmp_path, "bad")
