"""Scoped external records. SQLite owns the catalog and BM25 index, never the source books."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter
from dev_slm.memory.batcher import EpisodicMemoryBatch, pack_chunk_episodes
from dev_slm.memory.store import TokenIdEpisodicStore, extract_index_terms
from dev_slm.tokenizer import DevelopmentalTokenizer

COLLECTIONS = ("semantic", "episodic", "procedural")
SPLITS = ("reference", "train", "development", "confirmation")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tokenizer_id(tok: DevelopmentalTokenizer) -> str:
    return digest(tok._tok.to_str().encode())


@dataclass(frozen=True)
class Scope:
    world: str
    split: str = "development"
    edition: int = 1
    session: str = ""
    time: int = 0
    grants: tuple[str, ...] = ("public",)

    def __post_init__(self):
        if not self.world or self.split not in SPLITS or not self.grants or self.edition < 1:
            raise ValueError("Expected an explicit world, partition, edition and permissions")


@dataclass(frozen=True)
class Record:
    """A version of one immutable source span. Keys are local to a namespace and scope."""

    namespace: str
    key: str
    collection: str
    text: str
    document: str
    version: int = 1
    offset: int = 0
    start: int = 0
    until: int | None = None
    access: str = "public"
    parent: str = ""
    previous: str = ""
    following: str = ""
    session: str = ""

    @property
    def uid(self) -> str:
        return f"{self.namespace}/{self.key}@{self.version}"


@dataclass(frozen=True)
class Hit:
    row: int
    record: Record
    ids: tuple[int, ...]
    origins: tuple[str, ...]


@dataclass(frozen=True)
class Read:
    scope: Scope
    revision: int
    hits: tuple[Hit, ...]
    searches: tuple[dict, ...]
    stop: str

    @property
    def tokens(self) -> int:
        return sum(len(h.ids) for h in self.hits)

    @property
    def visible(self) -> set[str]:
        return {origin for hit in self.hits for origin in hit.origins}


def _terms(text: str) -> list[str]:
    # Encode protected punctuation as searchable words too. Never interpolate FTS syntax.
    return [t.encode().hex() for t in extract_index_terms(text)]


class MemoryManager(AbstractContextManager):
    def __init__(self, tokenizer: DevelopmentalTokenizer, path: str | Path = ":memory:"):
        self.tok = tokenizer
        self.filter = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(tokenizer TEXT PRIMARY KEY, revision INTEGER);
        CREATE TABLE IF NOT EXISTS sources(namespace TEXT PRIMARY KEY, manifest TEXT);
        CREATE TABLE IF NOT EXISTS spans(
            id INTEGER PRIMARY KEY, world TEXT, split TEXT, edition INTEGER, session TEXT,
            namespace TEXT, key TEXT, version INTEGER, kind TEXT, access TEXT, start INTEGER,
            expiry INTEGER, hash TEXT, ids TEXT, payload TEXT,
            UNIQUE(world,split,edition,namespace,key,version));
        CREATE INDEX IF NOT EXISTS duplicates ON spans(hash);
        CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(words);
        """)
        row = self.db.execute("SELECT * FROM metadata").fetchone()
        if row is None:
            with self.db:
                self.db.execute("INSERT INTO metadata VALUES (?,0)", (tokenizer_id(tokenizer),))
        elif row["tokenizer"] != tokenizer_id(tokenizer):
            self.db.close()
            raise ValueError("Library tokenizer mismatch")

    def __exit__(self, *exc):
        self.db.close()

    @property
    def revision(self):
        return self.db.execute("SELECT revision FROM metadata").fetchone()[0]

    def manifests(self) -> dict:
        return {r[0]: json.loads(r[1]) for r in self.db.execute("SELECT * FROM sources")}

    def _insert(self, scope: Scope, r: Record, ids: list[int]):
        if (
            r.collection not in COLLECTIONS
            or not r.document
            or not r.text.strip()
            or not ids
            or min(r.version, r.offset + 1) < 1
            or r.until is not None
            and r.until <= r.start
            or any(not s or "/" in s or "@" in s for s in (r.namespace, r.key))
            or r.session
            and r.session != scope.session
        ):
            raise ValueError("Invalid source, interval, version or namespace")
        packed = json.dumps(ids, separators=(",", ":"))
        cursor = self.db.execute(
            "INSERT INTO spans VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                scope.world,
                scope.split,
                scope.edition,
                r.session,
                r.namespace,
                r.key,
                r.version,
                r.collection,
                r.access,
                r.start,
                r.until,
                digest(packed.encode()),
                packed,
                json.dumps(asdict(r)),
            ),
        )
        self.db.execute("INSERT INTO terms(rowid,words) VALUES(?,?)", (cursor.lastrowid, " ".join(_terms(r.text))))

    def publish(self, scope: Scope, records: Iterable[Record]):
        """Atomic append. A newer version supersedes a record at its effective time."""
        with self.db:
            for r in records:
                if not self.filter.is_safe_document(r.text):
                    raise ValueError("Record failed the leakage filter")
                if self.db.execute("SELECT 1 FROM sources WHERE namespace=?", (r.namespace,)).fetchone():
                    raise ValueError("Imported source namespaces are immutable")
                if scope.session:
                    # Scope all writes in a private session, including records with default access.
                    if r.session and r.session != scope.session:
                        raise ValueError("Mismatched session")
                    r = replace(r, session=scope.session, namespace=f"{digest(scope.session.encode())}.{r.namespace}")
                self._insert(scope, r, self.tok.encode(r.text))
            self.db.execute("UPDATE metadata SET revision=revision+1")

    def import_store(
        self, path: Path, namespace: str, tokenizer_path: Path, snapshot: str, collection: str = "episodic"
    ) -> dict:
        """Read-only legacy import into the reference partition. Never attach it to generated worlds."""
        if tokenizer_id(DevelopmentalTokenizer.load(tokenizer_path)) != tokenizer_id(self.tok):
            raise ValueError("Source tokenizer mismatch")
        raw = (path / "episodic_store.json").read_bytes()
        rows = json.loads(raw)["episodes"]
        audit = Counter()
        scope = Scope("archive", "reference")
        with self.db:
            if self.db.execute("SELECT 1 FROM spans WHERE namespace=?", (namespace,)).fetchone():
                raise ValueError("Source namespace already exists")
            for row in rows:
                if row["pinned"]:
                    audit["pinned"] += 1
                elif row.get("doc_id") is None or not row["text"].strip():
                    audit["unknown_origin"] += 1
                elif not self.filter.is_safe_document(row["text"]):
                    audit["leakage"] += 1
                elif self.tok.encode(row["text"]) != row["token_ids"]:
                    audit["id_mismatch"] += 1
                else:
                    self._insert(
                        scope,
                        Record(namespace, str(row["episode_id"]), collection, row["text"], str(row["doc_id"])),
                        row["token_ids"],
                    )
                    audit["indexed"] += 1
            manifest = dict(
                snapshot=snapshot,
                sha256=digest(raw),
                tokenizer_sha256=digest(tokenizer_path.read_bytes()),
                collection=collection,
                split="reference",
                rows=len(rows),
                audit=dict(audit),
            )
            self.db.execute("INSERT INTO sources VALUES(?,?)", (namespace, json.dumps(manifest)))
            self.db.execute("UPDATE metadata SET revision=revision+1")
        return manifest

    @staticmethod
    def _where(scope):
        sql = (
            """s.world=? AND s.split=? AND s.edition=? AND (s.session='' OR s.session=?)
            AND s.start<=? AND (s.expiry IS NULL OR s.expiry>?)
            AND s.access IN ("""
            + ",".join("?" for _ in scope.grants)
            + """)
            AND NOT EXISTS (SELECT 1 FROM spans newer WHERE
              (newer.world,newer.split,newer.edition,newer.namespace,newer.key)=
              (s.world,s.split,s.edition,s.namespace,s.key) AND newer.session=s.session
              AND newer.version>s.version AND newer.start<=?)"""
        )
        return sql, (
            scope.world,
            scope.split,
            scope.edition,
            scope.session,
            scope.time,
            scope.time,
            *scope.grants,
            scope.time,
        )

    def _hit(self, row, scope):
        where, args = self._where(scope)
        origins = tuple(
            r[0]
            for r in self.db.execute(
                "SELECT namespace||'/'||key||'@'||version FROM spans s WHERE hash=? AND " + where + " ORDER BY 1",
                (row["hash"], *args),
            )
        )
        return Hit(row["id"], Record(**json.loads(row["payload"])), tuple(json.loads(row["ids"])), origins)

    def _rank(self, scope, terms, links):
        where, args = self._where(scope)
        scores = Counter()
        rows = {}
        for kind in COLLECTIONS:
            if not terms:
                break
            matches = self.db.execute(
                "SELECT s.* FROM terms JOIN spans s ON s.id=terms.rowid WHERE terms MATCH ? AND kind=? AND "
                + where
                + " ORDER BY bm25(terms),s.id LIMIT 8",
                (" OR ".join(terms), kind, *args),
            )
            used = set()
            for row in matches:
                if row["hash"] in used:
                    continue
                used.add(row["hash"])
                scores[row["hash"]] += 1 / (60 + len(used))
                rows.setdefault(row["hash"], row)
        for ns, key in sorted(links)[:8]:
            row = self.db.execute(
                "SELECT * FROM spans s WHERE namespace=? AND key=? AND " + where, (ns, key, *args)
            ).fetchone()
            if row:
                scores[row["hash"]] += 1 / 61
                rows.setdefault(row["hash"], row)
        return [self._hit(rows[k], scope) for k, _ in scores.most_common()]

    def read(
        self, scope: Scope, query: str, *, calls: int = 4, budget: int = 96, exclude: Iterable[tuple[int, ...]] = ()
    ) -> Read:
        """Expand only visible terms and section links. Retain complete records in one bounded pool."""
        if not 1 <= calls <= 4 or not 1 <= budget <= 96:
            raise ValueError("Use 1-4 searches and 1-96 source tokens")
        revision = self.revision
        terms = list(dict.fromkeys(_terms(query)))[:32]
        seen = set(terms)
        blocked = set(exclude)
        hits, trace = [], []
        links = set()
        remaining, stop = budget, "call_limit"
        for _ in range(calls):
            candidates = self._rank(scope, terms, links)
            added = []
            for hit in candidates:
                if hit.ids in blocked or len(hit.ids) > remaining:
                    continue
                blocked.add(hit.ids)
                added.append(hit)
                remaining -= len(hit.ids)
            hits.extend(added)
            trace.append(
                dict(
                    query=[bytes.fromhex(t).decode() for t in terms],
                    links=sorted(links),
                    candidates=[h.record.uid for h in candidates],
                    selected=[h.record.uid for h in hits],
                    tokens=budget - remaining,
                )
            )
            terms = list(dict.fromkeys(t for h in added for t in _terms(h.record.text) if t not in seen))[:32]
            seen.update(terms)
            links = {
                (h.record.namespace, k)
                for h in added
                for k in (h.record.previous, h.record.following, h.record.parent)
                if k
            }
            if not remaining or not added or not (terms or links):
                stop = "full" if not remaining else "exhausted"
                break
        return Read(scope, revision, tuple(hits), tuple(trace), stop)

    def supplied(self, scope: Scope, keys: Iterable[str]) -> Read:
        """Diagnostic only. No retrieval. The evaluator supplies an unordered set of records."""
        where, args = self._where(scope)
        wanted = set(keys)
        hits = []
        for row in self.db.execute("SELECT * FROM spans s WHERE " + where + " ORDER BY id", args):
            uid = f"{row['namespace']}/{row['key']}@{row['version']}"
            if uid in wanted:
                hit = self._hit(row, scope)
                hits.append(hit)
                wanted.difference_update(hit.origins)
        read = Read(scope, self.revision, tuple(hits), (), "supplied")
        if wanted or read.tokens > 96:
            raise ValueError("Unavailable or oversized supplied support")
        return read

    def pack(self, read: Read, *, chunk_size: int = 128) -> EpisodicMemoryBatch | None:
        """Revalidate the selected snapshot before each forward. No persistent projection cache."""
        if read.revision != self.revision:
            raise ValueError("Stale read after library update")
        if not read.hits:
            return None
        store = TokenIdEpisodicStore(max_episodes=len(read.hits))
        where, args = self._where(read.scope)
        ids, origins = [], []
        for h in read.hits:
            row = self.db.execute("SELECT * FROM spans s WHERE id=? AND " + where, (h.row, *args)).fetchone()
            if not row or self._hit(row, read.scope) != h:
                raise ValueError("Unknown, inaccessible or changed record")
            ids.append(store.add_episode(h.record.text, h.ids))
            origins.extend((0, h.row, h.record.offset + i, h.record.version) for i in range(len(h.ids)))
        if len(origins) > 96:
            raise ValueError("Evidence exceeds 96 tokens")
        batch = pack_chunk_episodes(store, [[ids]], k_mem=96, pad_id=self.tok.pad_id, chunk_size=chunk_size)
        batch.origins[0, 0, : len(origins)] = torch.tensor(origins)
        return batch
