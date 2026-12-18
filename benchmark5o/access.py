"""5O retrieval. Build relevance statistics from the authorized live rows for this exact read."""

import json
from dataclasses import replace

from benchmark_v2.access import deliver as original
from dev_slm.memory.library import MemoryManager, Record

from .forms import choices, period, signals
from .language import Observation


class ScopedLibrary(MemoryManager):
    def read(self, scope, query, **kwargs):
        revision = self.revision
        where, args = self._where(scope)
        ids = {}
        # The shared FTS table never participates, even in document-frequency statistics.
        with MemoryManager(self.tok) as snapshot:
            with snapshot.db:
                for row in self.db.execute("SELECT * FROM spans s WHERE " + where + " ORDER BY id", args):
                    entry = Record(**json.loads(row["payload"]))
                    snapshot._insert(scope, entry, json.loads(row["ids"]))
                    ids[len(ids) + 1] = row["id"]
            result = snapshot.read(scope, query, **kwargs)
            hits = tuple(replace(h, row=ids[h.row]) for h in result.hits)
        if self.revision != revision:
            raise ValueError("Catalog changed during search")
        # The owning manager revalidates the original rows and revision on pack.
        return replace(result, hits=hits, revision=revision)


def deliver(t, tok, manager, history=""):
    if not isinstance(manager, ScopedLibrary):
        raise ValueError("Scoped library required")
    d, read = original(t, tok, manager, history)
    w = t.world
    reality = ""
    if w.op == "perspective":
        reality = choices(w)[(w.number // 2) % 2 ^ int(t.variant == "reality")]
    lamps = signals(w, t.variant) if t.variant in ("signal_a", "signal_b") else ()
    view = Observation(
        d.view.question, d.view.fields, d.view.records, d.view.local, d.view.history, period(w), reality, lamps
    )
    n = len(tok.encode(view.prompt))
    if n > 1004:
        raise ValueError("Prompt exceeds public budget")
    return replace(d, view=view, prompt_ids=n), read


def inspect(t, tok, history=""):
    with ScopedLibrary(tok) as manager:
        return deliver(t, tok, manager, history)[0]
