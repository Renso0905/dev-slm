"""Visibility, retrieval and provenance for the external catalog."""

import hashlib
import json
import sqlite3
from dataclasses import replace

import pytest

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer


@pytest.fixture(scope="module")
def tok():
    return DevelopmentalTokenizer.train(["silver gear switch open shut tool latch spare"] * 4, vocab_size=512)


def test_scoped_search_and_invalidation(tok, tmp_path):
    path = tmp_path / "library.sqlite"
    scope = Scope("mill")
    public = Record("manual", "9", "procedural", "open latch", "guide", offset=13, following="10")
    session = Record("turn", "5", "episodic", "silver switch", "log", session="pilot")
    pilot = replace(scope, session="pilot")
    with MemoryManager(tok, path) as m:
        m.publish(
            scope,
            [
                public,
                replace(public, key="10", text="spare tool", following=""),
                replace(public, key="11", access="restricted", text="latch password"),
                replace(public, key="12", text="latch future", start=4, until=6),
            ],
        )
        m.publish(pilot, [session])
        assert m.read(scope, "open", calls=1).visible == {public.uid}
        result = m.read(scope, "open")
        assert result.visible == {public.uid, "manual/10@1"}
        assert len(result.searches) <= 4
        assert m.pack(result).origins[0, 0, 0].tolist() == [0, result.hits[0].row, 13, 1]
        assert not m.read(replace(pilot, session="other"), "silver").visible
        assert not m.read(scope, "silver").visible
        assert m.read(pilot, "silver").visible == {hashlib.sha256(b"pilot").hexdigest() + "." + session.uid}
        for changed in (replace(scope, world="other"), replace(scope, split="train"), replace(scope, edition=2)):
            assert not m.read(changed, "open").hits
        assert "manual/11@1" in m.read(replace(scope, grants=("restricted",)), "latch").visible
        assert "manual/12@1" in m.read(replace(scope, time=5), "latch").visible
        assert "manual/12@1" not in m.read(replace(scope, time=6), "latch").visible
        m.publish(scope, [replace(public, version=2, text="shut latch")])
        with pytest.raises(ValueError, match="Stale"):
            m.pack(result)
        assert not m.read(scope, "open").hits
        assert "manual/9@2" in m.read(scope, "shut").visible
    with MemoryManager(tok, path) as reopened:
        assert not reopened.read(scope, "open").hits
        assert "manual/9@2" in reopened.read(scope, "shut").visible
    other = DevelopmentalTokenizer.train(["zebra planet"] * 5, vocab_size=512)
    with pytest.raises(ValueError, match="tokenizer"):
        MemoryManager(other, path)


def test_duplicate_origins_conflicts_and_budget(tok):
    scope = Scope("room")
    r = Record("one", "1", "semantic", "silver gear", "one")
    alias = replace(r, namespace="two", collection="episodic")
    conflict = replace(r, namespace="three", text="silver switch")
    with MemoryManager(tok) as m:
        m.publish(scope, [r, alias, conflict])
        read = m.read(scope, "silver")
        assert len(read.hits) == 2
        assert read.visible == {r.uid, alias.uid, conflict.uid}
        assert m.read(scope, "gear", budget=1).hits == ()
        assert not m.read(scope, "gear", exclude=[tuple(tok.encode(r.text))]).hits
        assert not m.read(scope, '"" ; ?').hits
        assert m.pack(m.read(scope, "unknown")) is None
        assert m.pack(read).chunk_tok_valid.sum() == read.tokens <= 96
        assert m.supplied(scope, [alias.uid]).visible == {alias.uid, r.uid}
        with pytest.raises(ValueError, match="Unavailable"):
            m.supplied(scope, ["missing"])
        for cap in (0, 97):
            with pytest.raises(ValueError):
                m.read(scope, "silver", budget=cap)
        with pytest.raises(ValueError):
            m.read(scope, "silver", calls=5)
        with pytest.raises(sqlite3.IntegrityError):
            m.publish(scope, [replace(r, key="other", text="spare tool"), r])
        assert not m.read(scope, "spare").hits


def test_archive_audit_immutable_and_isolated(tok, tmp_path):
    token_file = tmp_path / "tokenizer.json"
    tok.save(token_file)

    def row(i, text, **kwargs):
        return dict(dict(text=text, token_ids=tok.encode(text), episode_id=i, pinned=False, doc_id=0), **kwargs)

    rows = [
        row(0, "silver gear"),
        row(1, "open latch", pinned=True),
        row(2, "tool", doc_id=None),
        row(3, "silver", token_ids=[30]),
        row(4, "bear and fox."),
    ]
    path = tmp_path / "episodic_store.json"
    path.write_text(json.dumps({"episodes": rows}), encoding="utf8")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with MemoryManager(tok) as m:
        info = m.import_store(tmp_path, "test", token_file, "fixture")
        assert info["audit"] == dict(indexed=1, pinned=1, unknown_origin=1, id_mismatch=1, leakage=1)
        assert info["sha256"] == before == hashlib.sha256(path.read_bytes()).hexdigest()
        assert m.manifests()["test"] == info
        assert not m.read(Scope("archive"), "silver").visible
        assert m.read(Scope("archive", "reference"), "silver").visible == {"test/0@1"}
        with pytest.raises(ValueError, match="immutable"):
            m.publish(Scope("archive", "reference"), [Record("test", "0", "semantic", "replacement", "doc", version=2)])
