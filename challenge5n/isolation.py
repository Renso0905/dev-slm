"""Paired checks on the real library, with disposable in-memory public records only."""

from collections import Counter
from dataclasses import replace

from benchmark_v2.access import inspect
from benchmark_v2.forms import Card, trial, worlds
from dev_slm.memory.library import MemoryManager, Record, Scope

from .probes import require


def authorized_snapshot(t, tok):
    # A public audit counterfactual. Partition the catalog *before* computing relevance.
    allowed = tuple(c for c in t.cards if not c.denied)
    isolated = replace(t, cards=allowed, variant="decoy" if t.variant == "scope" else t.variant)
    return inspect(isolated, tok)


def attempts(tok):
    stats = Counter()
    cases = []
    for w in worlds():

        def get(v):
            return trial(w, "fixed_library", v)

        base = get("search")
        a = inspect(base, tok)
        scope = get("scope")
        masked = authorized_snapshot(scope, tok)
        actual = inspect(scope, tok)
        require(actual == masked, "Real denied rows influenced the scoped control")
        stats["identical_actual_scope_after_masking"] += 1
        stats["unpaired_decoy_and_scope"] += int(inspect(get("decoy"), tok).visible != actual.visible)
        for word, k in ((w.title, "topic"), ("Unlisted", "neutral")):
            extra = tuple(Card(f"den{i}", f"{word} {w.names[0]} section.", denied=True) for i in range(20))
            changed = replace(base, cards=base.cards + extra)
            d = inspect(changed, tok)
            stats[k + "_order_changes"] += int(a.visible != d.visible)
            stats[k + "_set_changes"] += int(set(a.visible) != set(d.visible))
            stats[k + "_support_losses"] += int(not d.supported)
            require(authorized_snapshot(changed, tok) == a, "Pre-ranking partition drift")
            stats["partitioned_identical"] += 1
            if k == "topic":
                other = d
                if a.visible != d.visible:
                    cases.append(w.number)
            else:
                stats["equal_row_count_topic_vs_neutral"] += int(d.visible != other.visible)
        rev = inspect(replace(base, cards=base.cards[::-1]), tok)
        stats["reverse_catalog_order_changes"] += int(a.visible != rev.visible)
        stats["reverse_catalog_support_losses"] += int(not rev.supported)
        require(inspect(base, tok) == a, "Reset changed evidence")
        stats["fresh_resets"] += 1
        require(not inspect(get("no_source"), tok).visible, "State persisted")
        for c in base.cards:
            if c.uid in base.required:
                omitted = replace(base, cards=tuple(r for r in base.cards if r != c))
                require(inspect(omitted, tok).supported is False, "Absent source retains credit")
                stats["physical_deletions"] += 1
    return dict(counts=dict(stats), topic_order_affected_public_indices=cases)


def lifecycle(tok):
    visitor = Scope("review", session="A")
    rows = [
        Record("demo", "a", "semantic", "Atlas shows Tom.", "demo"),
        Record("demo", "b", "semantic", "Atlas shows Mia.", "demo", access="internal"),
        Record("demo", "c", "semantic", "Atlas shows Ann.", "demo", start=2),
        Record("demo", "d", "semantic", "Atlas shows Sam.", "demo", until=1),
    ]
    with MemoryManager(tok) as manager:
        manager.publish(visitor, rows)
        manager.publish(replace(visitor, session="B"), [rows[0]])

        def ids(scope):
            read = manager.read(scope, "Atlas")
            manager.pack(read)
            return {h.record.key for h in read.hits}

        require(ids(visitor) == {"a", "d"} and ids(replace(visitor, session="B")) == {"a"}, "Session filter")
        require(ids(replace(visitor, time=2)) == {"a", "c"}, "Time filter")
        require(ids(replace(visitor, grants=("internal",))) == {"b"}, "Grant filter")
        require(not ids(replace(visitor, edition=2)) and not ids(replace(visitor, world="other")), "Wrong world")
        stale = manager.read(visitor, "Atlas")
        manager.publish(visitor, [replace(rows[0], text="Atlas shows Tim.", version=2)])
        try:
            manager.pack(stale)
        except ValueError:
            pass
        else:
            raise ValueError("Stale pack accepted")
        current = manager.read(visitor, "Atlas")
        require(all(hit.record.key != "a" or hit.record.version == 2 for hit in current.hits), "Stale version")
        require(any(hit.record.key == "a" for hit in current.hits), "Missing revision")
        try:
            manager.pack(replace(current, scope=replace(visitor, session="B")))
        except ValueError:
            return dict(
                stale_rejected=True,
                foreign_pack_rejected=True,
                filters=["time", "session", "grant", "world", "edition"],
            )
        raise ValueError("Foreign pack accepted")
