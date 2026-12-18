"""Challenge the live index, independently of the designated evidence in the assignment."""

from collections import Counter
from dataclasses import asdict, replace

from benchmark_v2.forms import Card
from challenge5n.probes import require
from dev_slm.memory.library import Record, Scope

from .access import ScopedLibrary, inspect
from .forms import trial, worlds


def signature(manager, scope):
    read = manager.read(scope, "Cedar Jane station")
    batch = manager.pack(read)
    ids = []
    if batch is not None:
        mask = batch.chunk_tok_valid[0, 0]
        ids = batch.unique_ep_ids.flatten()[batch.chunk_tok_flat_idx[0, 0][mask]].tolist()
    return [h.record.uid for h in read.hits], ids, read.searches


def boundary(tok):
    a = Scope("probe", session="viewer", time=3)
    row = Record("public", "route", "semantic", "Cedar Jane station open.", "map")
    hidden = replace(row, key="closed", text="Jane travels by train.")
    checks = []
    for name, target, record in (
        ("unrelated", replace(a, session="guest"), hidden),
        ("world", replace(a, world="alternate"), hidden),
        ("edition", replace(a, edition=2), hidden),
        ("grant", a, replace(hidden, access="staff")),
        ("future", a, replace(hidden, start=4)),
        ("expired", a, replace(hidden, until=3)),
        ("obsolete", a, replace(hidden, key="route", version=1)),
    ):
        with ScopedLibrary(tok) as manager:
            manager.publish(a, [replace(row, version=2)])
            before = signature(manager, a)
            old = manager.read(a, "station")
            manager.publish(target, [record])
            require(before == signature(manager, a) and len(before[0]) == 1, "Disallowed row affected search")
            try:
                manager.pack(old)
            except ValueError:
                checks.append(name)
            else:
                raise ValueError("Stale read accepted")
            if name in ("grant", "future", "expired", "unrelated"):
                b = {
                    "grant": replace(a, grants=("public", "staff")),
                    "future": replace(a, time=4),
                    "expired": replace(a, time=2),
                    "unrelated": target,
                }[name]
                require(any("closed@" in uid for uid in signature(manager, b)[0]), "New scope lost its evidence")
            wrong = replace(manager.read(a, "station"), scope=replace(a, session="no"))
            try:
                manager.pack(wrong)
            except ValueError:
                continue
            raise ValueError("Foreign pack accepted")
    return checks


def run(tok):
    stats = Counter()
    for w in worlds():
        t = trial(w, "fixed_library", "search")
        base = inspect(t, tok)
        altered = []
        for label in (w.title, "Unlisted"):
            added = tuple(Card(f"den{i}", f"{label} {w.names[0]} section.", denied=True) for i in range(20))
            d = inspect(replace(t, cards=t.cards + added), tok)
            require(d == base, "Hidden rows influenced a delivered observation")
            altered.append(d)
            stats["foreign_catalogs_unchanged"] += 1
        stats["foreign_content_order_differences"] += int(altered[0].visible != altered[1].visible)
        stats["foreign_content_pack_differences"] += int(altered[0].packed_sha256 != altered[1].packed_sha256)
        decoy = inspect(trial(w, "fixed_library", "decoy"), tok)
        denied = inspect(trial(w, "fixed_library", "scope"), tok)
        require(asdict(decoy) == asdict(denied), "Unpaired empty-source cases")
        stats["scope_matches_decoy"] += 1
        require(
            not inspect(trial(w, "fixed_library", "no_source"), tok).visible and inspect(t, tok) == base, "Reset drift"
        )
        stats["resets"] += 1
        rev = inspect(replace(t, cards=t.cards[::-1]), tok)
        stats["permitted_catalog_reordering"] += int(base.visible != rev.visible)
        stats["permitted_reverse_lost_support"] += int(not rev.supported)
        for c in t.cards:
            if c.uid in t.required:
                missing = replace(t, cards=tuple(r for r in t.cards if r != c))
                require(inspect(missing, tok).supported is False, "Missing support credited")
                stats["physical_deletions"] += 1
    return dict(stats, live_filters=boundary(tok))
