"""One world or audited document per row. All retrieval happens on the CPU."""

from collections import Counter
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch

from dev_slm.data.collator import CollatedBatch, build_prefix_lm_allow_mask
from dev_slm.data.worlds import Book, WorldGenerator, check_text
from dev_slm.memory.batcher import EpisodicMemoryBatch
from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm.train.development import POOL, SOURCES


@dataclass(frozen=True)
class Observation:
    book: Book
    ids: tuple[int, ...]
    source: str
    layout: str
    allowed: bool
    fixture: bool = False
    segments: tuple[tuple[int, ...], ...] = ()
    events: tuple = ()


def observation(window, tok, documents=None, *, fixture=False):
    """Original documents are never inferred from a shard name or corpus ratio."""
    if not fixture and hasattr(documents, "observe"):
        return documents.observe(window, tok)
    source = window["source"]
    enabled = window["memory"]
    layout = window["layout"]
    skill = window["skill"]
    if not POOL[SOURCES.index(source)]:
        if not fixture:
            if documents is None:
                raise ValueError("Document proof required")
            m, ids = documents.sample(window)
            records = ()
            # A previous passage in this same approved prose document is the only eligible book.
            if source != "replay" and len(ids) >= 1052:
                offset = len(ids) - 1020
                chunk = ids[max(0, offset - 96) : offset]
                text = tok.decode(list(chunk))
                if tuple(tok.encode(text)) == chunk:
                    records = (
                        Record("passage", "prior", "episodic", text, m.document, offset=m.offset + offset - len(chunk)),
                    )
            return Observation(Book(Scope(m.document, "train"), records), ids[-1020:], source, layout, enabled)
        # Exercise the shape of each missing adapter, never count as admitted material.
        sentence = {
            "english": "On a rainy afternoon the children carried their coats home.",
            "dialogue": 'She asked, "Will it rain?" He looked outside and nodded.',
            "replay": "The bird landed near the garden.",
        }[source]
        check_text(sentence)
        ids = tuple((tok.encode(sentence) * 200)[:1020])
        book = Book(
            Scope(str(window["world"]), "train"),
            (Record("weather", "0", "episodic", "Rain fell in the garden by the children's home.", "weather"),),
        )
        return Observation(book, ids, source, layout, enabled, True)
    if skill not in POOL[SOURCES.index(source)]:
        raise ValueError("Lesson outside primary purpose")
    index = window["id"]
    g = WorldGenerator(window["world"], "train")
    domain = (index + int(window["bucket"] == "transfer")) % 4
    w = g.world(domain, index)
    rng = g.rng(domain, index, "narrative")
    event = g.experience(index, skill, domain)
    records = event.book.records
    d = window["difficulty"]
    mode = window["retrieval"] % 11
    if records and mode == 1:
        old = replace(records[0], text="The entry was pending.")
        records = (old, replace(records[0], version=2), *records[1:])
    if mode == 2 or d:
        records += tuple(
            Record("other", str(j), "episodic", f"The {w.domain.noun} log has page {j}.", "index")
            for j in range(1 + min(d, 4))
        )
    prefix, tail = event.prefix, event.continuation
    if event.book.records and mode in (3, 4, 5):
        # Hide all bindings, leave a broken bridge, an irrelevant pool or nothing.
        records = tuple(r for r in records if r.collection != "episodic") if mode == 3 else ()
        if mode == 4:
            records = (Record("other", "note", "episodic", f"The {w.domain.noun} log was bound in cloth.", "log"),)
        prefix = f"I searched the {w.domain.noun} log. The entry I needed was missing."
        tail = " I could not tell. I asked for another page."
    book = Book(w.scope, records)
    local = (
        ""
        if enabled
        else " ".join(
            r.text
            for r in records
            if r.version > 1
            or not any(x.namespace == r.namespace and x.key == r.key and x.version > r.version for x in records)
        )
    )
    notes = [local]
    if window["practice"] is not None:
        warm = g.experience(index, window["practice"], domain)
        if not warm.book.records:
            notes.append(warm.prefix + warm.continuation)
        else:
            notes.append(f"I copied both labels into my notebook, {w.names[0]} and {w.names[1]}.")
    noun = w.domain.noun
    if skill == 0:
        length = 1 + index % 12
        letters = " ".join(rng.choices("bfgk", k=length))
        notes.append(f'I copied the code "{letters}" and waited. Later I wrote "{letters}" again.')
    if window["bucket"] == "transfer":
        notes.append(f'At the workshop someone asked, "May I inspect the {noun}?" We opened the log together.')
    # Continue a single log. Only outcomes of attempted actions are narrated.
    for turn in range(1, 100):
        actor, other = rng.sample(w.names, 2)
        prop = rng.choice(["rope", "box", "paper", "coat", "basket", "pencil", "card", "map"])
        place = rng.choice(["door", "window", "river", "bench", "table", "path"])
        if skill in (7, 8) and mode not in (3, 4, 5):
            side = w.names.index(actor)
            goal = rng.randrange(2)
            effect = "flashed" if side ^ w.binding ^ w.property_map ^ w.rule == goal else "went dark"
            note = f"I tried {actor} to {w.domain.goals[goal]} at the {noun}. The indicator {effect}."
        elif skill in (3, 5, 6, 9):
            middle = w.classes[turn % 2]
            note = f"{actor} passed the {prop} to {middle}. At the {place}, {middle} handed it to {other}."
        elif skill in (10, 11):
            note = f'{actor} said, "I left my {prop} by the {place}." {other} wrote this down.'
        elif skill in (0, 1, 2):
            note = f'I read the {noun} label "{actor}" near the {place} and copied "{actor}" onto the {prop}.'
        else:
            note = f"At the {place} I brought the {prop} to the {noun}. I checked {actor} and put {other} aside."
        if turn == 5 + min(d, 6):
            note = prefix + tail
        notes.append(f" Round {turn}. " + note)
        if turn % 10 == 0:
            text = " ".join(notes)
            ids = tok.encode(text)
            if len(ids) >= 1020:
                check_text(text)
                return Observation(book, tuple(ids[:1020]), source, layout, enabled, fixture)
    raise ValueError("Insufficient events")


def _pools(rows, inputs, tok, prefix, stats):
    # A bounded catalog lives for eight chunk reads. No historical index or session is opened.
    sources = {}
    tokens = []
    chunks = []
    for b, row in enumerate(rows):
        pools = []
        chunks.append(pools)
        scope = row.book.scope
        if scope.split != "train" or scope.session or any(r.session or r.access != "public" for r in row.book.records):
            raise ValueError("Foreign or private source")
        if not row.allowed:
            continue
        stats["enabled"] += 1
        with MemoryManager(tok) as manager:
            manager.publish(scope, row.book.records)
            # Reject a contaminated row wholesale before ranking. Never rank by future labels.
            for r in row.book.records:
                ids = tuple(tok.encode(r.text))
                if (
                    not ids
                    or any(x < 16 and x != 11 for x in ids)
                    or any(row.ids[j : j + len(ids)] == ids for j in range(len(row.ids) - len(ids) + 1))
                ):
                    raise ValueError("Reserved control or self-window evidence")
            found = False
            for start in range(0, 1024, 128):
                pool = []
                pools.append(pool)
                end = max(prefix or 0, start)
                if not end or start >= len(row.ids) + 4:
                    continue
                query = tok.decode(inputs[b, max(0, end - 128) : end].tolist())
                read = manager.read(scope, query, calls=4, budget=96)
                manager.pack(read)
                stats["attempts"] += 1
                stats["calls"] += len(read.searches)
                stats["hits"] += int(bool(read.hits))
                found |= bool(read.hits)
                for h in read.hits:
                    key = (scope.world, scope.edition, h.record.uid, h.record.document, h.record.offset)
                    if key not in sources:
                        sources[key] = len(tokens)
                        tokens.append(h.ids)
                    u = sources[key]
                    if tokens[u] != h.ids:
                        raise ValueError("Conflicting active version")
                    pool.extend((u, j, h.record.offset + j, h.record.version) for j in range(len(h.ids)))
            stats["attempted_windows"] += 1
            stats["nonempty_windows"] += int(found)
    stats["empty"] = stats["attempts"] - stats["hits"]
    stats["unique_sources"] = len(tokens)
    if not tokens:
        return None, []
    length = max(map(len, tokens))
    ids = torch.full((len(tokens), length), tok.pad_id)
    for u, seq in enumerate(tokens):
        ids[u, : len(seq)] = torch.tensor(seq)
    flat = torch.zeros((len(rows), 8, 96), dtype=torch.long)
    ep = torch.zeros_like(flat)
    origins = torch.full((*flat.shape, 4), -1)
    for b, pools in enumerate(chunks):
        for j, pool in enumerate(pools):
            if pool:
                u, col, offset, version = torch.tensor(pool).T
                ep[b, j, : len(pool)] = u
                flat[b, j, : len(pool)] = u * length + col
                origins[b, j, : len(pool)] = torch.stack([torch.zeros_like(u), u, offset, version], 1)
    valid = origins[..., 0] >= 0
    # Only single-record observed naming events have a positive without a solver.
    positives = torch.full((len(rows),), -1)
    if prefix and len(tokens) > 1:
        for b, row in enumerate(rows):
            if row.source != "naming" or len(row.book.records) != 1 or not valid[b, 0].any():
                continue
            record = row.book.records[0]
            title, sep, _ = record.text.partition(":")
            if record.key != "tag" or not sep or record.version != 1 or not title:
                continue
            # Only an explicit lookup in the public prefix. No private labels or later text.
            if title not in tok.decode(inputs[b, :prefix].tolist()):
                continue
            u = int(ep[b, 0, 0])
            if list(sources)[u][:3] != (row.book.scope.world, row.book.scope.edition, record.uid):
                continue
            # The loss uses all keys in the microbatch. Reject ambiguous or identical negatives.
            if any(
                j != u and (t == tokens[u] or tok.decode(list(t)).startswith(title + ":")) for j, t in enumerate(tokens)
            ):
                continue
            positives[b] = u
    targets = positives if (positives >= 0).any() else None
    return EpisodicMemoryBatch(ids, ids != tok.pad_id, flat, ep, valid, 128, targets, origins), list(sources)


@dataclass
class Prepared:
    batch: CollatedBatch
    memory: EpisodicMemoryBatch | None
    stats: dict
    origins: list
    segments: tuple[CollatedBatch, ...] = ()


def separate_segments(rows, tok):
    """Each additional record gets its own causal sequence, without evidence or register reuse."""
    groups = {}
    for row in rows:
        if row.segments and (row.book.records or row.source not in ("english", "dialogue", "replay")):
            raise ValueError("Only external records without a book may share a budget")
        if len(row.ids) + sum(map(len, row.segments)) > 1020:
            raise ValueError("Window budget exceeded")
        for segment in row.segments:
            if not segment or any((x < 16 and x != 11) or x >= 8192 for x in segment):
                raise ValueError("Invalid segment")
            groups.setdefault((len(segment) - 1) // 128, []).append(segment)
    for group in groups.values():
        width = max(map(len, group))
        x = np.full((len(group), width), tok.pad_id, dtype=np.int64)
        y = np.full((len(group), 4, width), -100, dtype=np.int64)
        for i, segment in enumerate(group):
            x[i, : len(segment)] = segment
            seq = (*segment, tok.eos_id)
            for ahead in range(1, min(5, len(seq))):
                y[i, ahead - 1, : len(seq) - ahead] = seq[ahead:]
        # Right padding never precedes a scored position. Causal attention is sufficient.
        yield CollatedBatch("causal_ntp", x, y[:, 0], y[:, 1:], None, None)


def collate(rows, tok, *, audit=None):
    start = perf_counter()
    mode = rows[0].layout
    if mode not in ("prefix_lm", "causal_ntp") or any(row.layout != mode for row in rows):
        raise ValueError("Bucket by layout")
    p = 96 if mode == "prefix_lm" else None
    x = np.full((len(rows), 1024), tok.pad_id, dtype=np.int64)
    y = np.full((len(rows), 4, 1024), -100, dtype=np.int64)
    for b, row in enumerate(rows):
        if not 129 <= len(row.ids) <= 1020 or any((v < 16 and v != 11) or v >= 8192 for v in row.ids):
            raise ValueError("Invalid control, vocabulary or row length")
        seq = np.array((*row.ids[:96], *tok.reg_ids, *row.ids[96:], tok.eos_id))
        x[b, : len(seq) - 1] = seq[:-1]
        for ahead in range(1, 5):
            src = np.arange(len(seq) - ahead)
            # No horizon may jump across the thinking boundary.
            legal = (src >= 99) | ((src + ahead < 96) & (p is None))
            y[b, ahead - 1, src[legal]] = seq[src[legal] + ahead]
    allow = build_prefix_lm_allow_mask(1024, p) if p else None
    valid = x != tok.pad_id
    if not valid.all():
        base = allow if p else np.tri(1024, dtype=bool)
        allow = (base & valid[:, :, None] & valid[:, None, :]) | np.eye(1024, dtype=bool)
    batch = CollatedBatch(mode, x, y[:, 0], y[:, 1:], p, allow)
    stats = Counter(dict.fromkeys(["enabled", "attempts", "hits", "calls", "attempted_windows", "nonempty_windows"], 0))
    mem, origins = _pools(rows, x, tok, p, stats)
    segments = tuple(separate_segments(rows, tok))
    scored = (y != -100).sum((0, 2))
    for part in segments:
        scored[0] += (part.ntp_labels != -100).sum()
        scored[1:] += (part.mtp_labels != -100).sum((0, 2))
    padded = int((~valid).sum()) - sum(int((s.ntp_labels != -100).sum()) for s in segments)
    prepared = Prepared(
        batch,
        mem,
        dict(
            stats,
            physical=x.size,
            valid=x.size - padded,
            compute_positions=x.size + sum(s.input_ids.size for s in segments),
            padding=padded,
            padding_warning=padded / x.size > 0.15,
            scored=scored.tolist(),
            duplicates=len(rows) - len({r.ids for r in rows}),
            sources=dict(Counter(r.source for r in rows)),
            fixture=any(r.fixture for r in rows),
            cpu_seconds=perf_counter() - start,
        ),
        origins,
        segments,
    )
    scored_by_source = Counter()
    for i, row in enumerate(rows):
        scored_by_source[row.source] += int((y[i, 0] != -100).sum()) + sum(map(len, row.segments))
    prepared.stats["by_source"] = dict(scored_by_source)
    if mem is not None and mem.target_pos_ep_idx is not None:
        for i, key in enumerate(mem.target_pos_ep_idx.tolist()):
            if key < 0:
                continue
            if origins[key][0] != rows[i].book.scope.world or not any(
                j != key and not torch.equal(mem.unique_ep_ids[j], mem.unique_ep_ids[key]) for j in range(len(origins))
            ):
                mem.target_pos_ep_idx[i] = -1
        if (mem.target_pos_ep_idx < 0).all():
            prepared.memory = replace(mem, target_pos_ep_idx=None)
    prepared.stats["positives"] = (
        0
        if prepared.memory is None or prepared.memory.target_pos_ep_idx is None
        else int((prepared.memory.target_pos_ep_idx >= 0).sum())
    )
    if any(r.events for r in rows):
        from dev_slm.data.decision import verify

        logs = verify(prepared, rows, tok)
        if audit is not None:
            audit.extend(logs)
    return prepared


def microbatches(plan, tok, documents=None, *, size=8, fixture=False):
    if size not in (4, 8) or len(plan["windows"]) != 32:
        raise ValueError("Expected 8 x 4 or 4 x 8")
    for start in range(0, 32, size):
        yield collate(
            [observation(w, tok, documents, fixture=fixture) for w in plan["windows"][start : start + size]], tok
        )
