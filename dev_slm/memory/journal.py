"""Disk-backed, single-writer observation journal. Each SQLite file is one isolated session."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from itertools import chain, groupby
from pathlib import Path

from dev_slm.memory.store import extract_index_terms


class EpisodeJournal:
    def __init__(self, path, tokenizer):
        self.tok = tokenizer
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        try:
            self.db.executescript("""
                PRAGMA cache_size=-2048;
                CREATE TABLE IF NOT EXISTS metadata (label TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, slot TEXT, original TEXT NOT NULL, active INTEGER NOT NULL);
                CREATE UNIQUE INDEX IF NOT EXISTS current_slot ON turns(slot) WHERE active=1;
                CREATE TABLE IF NOT EXISTS spans (
                    id INTEGER PRIMARY KEY, turn INTEGER NOT NULL, tokens TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS span_turn ON spans(turn);
                CREATE TABLE IF NOT EXISTS postings (
                    term TEXT NOT NULL, span INTEGER NOT NULL, PRIMARY KEY(term,span)) WITHOUT ROWID;
            """)
            version = hashlib.sha256(tokenizer._tok.to_str().encode()).hexdigest()
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('tokenizer',?)", (version,))
                if self.db.execute("SELECT value FROM metadata WHERE label='tokenizer'").fetchone()[0] != version:
                    raise ValueError("Session tokenizer mismatch")
        except Exception:
            self.db.close()
            raise

    def append(self, text, slot=None):
        if not text.strip() or (slot is not None and not slot.strip()):
            raise ValueError("Expected nonempty observation and slot")
        ids = self.tok.encode(text + "\n")
        with self.db:
            changed = self.db.execute("UPDATE turns SET active=0 WHERE slot=? AND active=1", (slot,)).rowcount
            turn = self.db.execute("INSERT INTO turns(slot,original,active) VALUES (?,?,1)", (slot, text)).lastrowid
            for start in range(0, len(ids), 48):
                part = ids[start : start + 48]
                span = self.db.execute(
                    "INSERT INTO spans(turn,tokens) VALUES (?,?)", (turn, json.dumps(part))
                ).lastrowid
                terms = set(extract_index_terms(self.tok.decode(part)))
                self.db.executemany("INSERT INTO postings VALUES (?,?)", ((t, span) for t in sorted(terms)))
        return turn, ids, bool(changed)

    def active_turns(self):
        """Keep original prefill boundaries on replay without loading all turns."""
        rows = self.db.execute("""SELECT s.turn,s.tokens FROM spans s JOIN turns t ON t.id=s.turn
                                WHERE t.active=1 ORDER BY s.id""")
        for _, spans in groupby(rows, key=lambda row: row[0]):
            yield chain.from_iterable(json.loads(ids) for _, ids in spans)

    def replay(self):
        yield from chain.from_iterable(self.active_turns())

    def recall(self, query, budget=96):
        """Bound candidate memory by the number of query terms and recent postings per term."""
        ranks = Counter()
        for term in sorted(set(extract_index_terms(query)))[:16]:
            hits = self.db.execute(
                """SELECT p.span FROM postings p JOIN spans s ON p.span=s.id
                JOIN turns t ON t.id=s.turn WHERE p.term=? AND t.active=1 ORDER BY p.span DESC LIMIT 32""",
                (term,),
            ).fetchall()
            for (span,) in hits:
                ranks[span] += 1 / len(hits)
        accepted = []
        for span in sorted(ranks, key=lambda i: (-ranks[i], -i)):
            turn, tokens = self.db.execute("SELECT turn,tokens FROM spans WHERE id=?", (span,)).fetchone()
            ids = json.loads(tokens)
            if len(ids) <= budget:
                accepted.append((turn, span, ids))
                budget -= len(ids)
                if len(accepted) == 4:
                    break
        return sorted(accepted, key=lambda hit: hit[1])

    def recent_spans(self, token_limit):
        """Only return spans still entirely present in the exact trailing window."""
        rows = self.db.execute("""SELECT s.id,s.tokens FROM spans s JOIN turns t ON t.id=s.turn
                                WHERE t.active=1 ORDER BY s.id DESC""")
        for span, tokens in rows:
            token_limit -= len(json.loads(tokens))
            if token_limit < 0:
                break
            yield span

    def close(self):
        self.db.close()
