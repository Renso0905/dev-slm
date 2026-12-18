"""5N public-only tests with local, synthetic fixtures. No checkpoint, training store or external suite."""

import ast
import json
from hashlib import sha256
from pathlib import Path

import pytest

from challenge5n.cross import THEMES, render
from challenge5n.exposure import Screen, frame_pairs, read
from challenge5n.failure import mutate
from challenge5n.isolation import lifecycle
from challenge5n.probes import bound, by_header, precision
from challenge5n.reader import Page, answer, pages, switch, voice
from challenge5n.report import validate
from challenge5n.structure import compare


def test_solver_imports_no_project_code():
    tree = ast.parse(Path("challenge5n/reader.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in ("dataclasses", "collections")
        if isinstance(node, ast.Import):
            assert [a.name for a in node.names] == ["re"]


def test_fenced_data_only():
    fixture = """| fixed_library | search | Wrong | bogus |
```text
Sections: arrival, boarding.
X. Where will May arrive?
Reply:
X boarding. May boards Red. Jo boards Blue.
X arrival. Red ends at Here. Blue ends at There.
Y arrival. Red ends at There. Blue ends at Here.
```
"""
    (page,) = pages(fixture)
    assert answer(page) == "Here"
    assert answer(page.change("arrival")) == "need arrival"
    assert answer(page.change("boarding", switch("May boards Red. Jo boards Blue."))) == "There"


def test_agreement_is_not_conflict():
    p = Page(
        "A",
        "Who taught in the original exchange?",
        ("original",),
        ("A original. Lee taught Kay.", "A original. Lee taught Kay."),
    )
    assert answer(p) == "Lee" and by_header(p) == "conflict"
    assert answer(Page("A", p.question, p.headings, (p.lines[0], "A original. Kay taught Lee."))) == "conflict"


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.title)
def test_voice_counterexample(theme):
    p = Page(
        "A",
        "Who plays the same role as Kay in the parallel exchange?",
        ("original", "parallel"),
        ("A original. Lee taught Kay.", "A parallel. Matt learned from Kim."),
    )
    assert voice("Matt learned from Kim.") == "Kim taught Matt."
    for flip in (True, False):
        x = render(p, theme, flip, True)
        assert answer(x) == "Matt"
        assert answer(x, position=True) == ("Kim" if flip else "Matt")


def test_transfer_requires_relationship():
    p = Page(
        "A",
        "Which token wins at Far?",
        ("contest", "custom"),
        ("A contest. mint wins at Near. silk loses at Near.", "A custom. Token table Far opposes Near."),
    )
    assert answer(p) == "silk" and answer(p, position=True) == "mint"
    assert answer(p.change("custom", switch("Token table Far opposes Near."))) == "mint"


def test_mutations_and_bounds():
    out = mutate()
    assert out["timeout"]["primary"] == 0 and out["missing"]["repair"] == 0
    assert bound(["one", "one", "other"], ["A", "B", "B"]) == 2
    assert precision()["projected_512_by_cluster_correlation"]["1"]["effective_families"] == 64


class Tiny:
    pad_id = 0

    def __init__(self):
        self._tok = self

    def to_str(self):
        return "audit"

    def encode(self, text):
        return list(text.encode())


def test_exposure_and_no_boundary_join(tmp_path):
    unit = "red tram boards now here"
    screen = Screen(Tiny(), {unit}, {tuple(range(32))}, set())
    screen.add("full", unit, list(unit.encode()))
    screen.add("left", "red tram", list(range(16)))
    screen.add("right", "boards now here", list(range(16, 32)))
    screen.add("long", "One red tram boards now here.", list(range(32)))
    assert screen.counts["left"]["five_word"] == screen.counts["right"]["span32"] == 0
    assert all(screen.counts["full"][k] == 1 for k in ("five_word", "tokens", "jaccard80", "normalized"))
    assert screen.counts["long"]["contained_either_direction"] == screen.counts["long"]["span32"] == 1
    assert frame_pairs("ava boards train. train ends at park.") == {("boards", "ends at")}
    f = tmp_path / "sample"
    f.write_bytes(b"changed")
    with pytest.raises(ValueError):
        read(f, "untrusted")


def test_role_graph_checks_endpoints():
    start = "jo lent the cup to ed. jess borrowed the cup from bill. in the second loan the same role as jo went to "
    assert compare(start + "bill.")["opposite_voices"] == 1
    assert compare(start + "jess.")["consistent_loan_roles"] == 0


def test_lifecycle():
    assert lifecycle(Tiny())["foreign_pack_rejected"]


def test_completion_and_response_tampering(tmp_path):
    d = tmp_path / "example"
    files = d / "responses"
    files.mkdir(parents=True)
    (d / "identity.json").write_bytes(b"{}")
    h = sha256(b"{}")
    for i in range(320):
        f = files / f"{i:03}.json"
        f.write_bytes(b"{}")
        h.update(f.name.encode())
        h.update(b"{}")
    c = dict(log=h.hexdigest(), steps=0)
    summary = dict(example=dict(identity={}, completion=c))
    (d / "complete.json").write_text(json.dumps(c))
    assert len(validate(tmp_path, "example", summary)) == 320
    (d / "complete.json").write_text(json.dumps(c | dict(steps=1)))
    with pytest.raises(ValueError, match="sidecar"):
        validate(tmp_path, "example", summary)
    (d / "complete.json").write_text(json.dumps(c))
    (files / "117.json").write_bytes(b'{"extra":true}')
    with pytest.raises(ValueError, match="digest"):
        validate(tmp_path, "example", summary)
