"""Version-aware rerun of the 5N challenge tests on what the 5O reader actually received."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product

from benchmark_v2.controls import edition, shortcuts
from benchmark_v2.forms import reorder
from benchmark_v2.reference import View
from challenge5n.cross import THEMES, render
from challenge5n.probes import bound, by_header, require
from challenge5n.reader import one, switch, voice

from .forms import CORE, SIX, choices, worlds
from .language import reference
from .reader import grounded, interpret, parse_view, read


def parsed(v):
    page, date, _ = parse_view(v.prompt, v.records)
    return grounded(page, date)


def plain(v):
    p = parsed(v)
    q = v.question.replace("Who corresponds to ", "Who plays the same role as ")
    return View(q, v.fields, tuple(r for r in p.lines if r.split(". ", 1)[0].split()[-1] in v.fields))


def legacy(entries):
    """Old copy heuristics get dates resolved for free. Stale control reads the original edition."""
    archive = {}
    base = {}
    for t, d in entries:
        if t.variant == "search" and t.access == "fixed_library":
            archive.update(edition(plain(d.view)))
            base[d.view.question] = d.view
    replies = defaultdict(dict)
    for t, d in entries:
        v = d.view
        if (t.access, t.variant) not in CORE:
            continue
        values = shortcuts(plain(v), d.prompt_ids, archive)
        if t.variant in SIX:
            # Replace the book only. Leave the current request intact.
            first = next(x for x in base.values() if x.question.split(".")[0] == v.question.split(".")[0])
            values["stale"] = reference(replace(v, records=first.records))
            values["position"] = read(v.prompt, v.records, position=True)
        for key, value in values.items():
            replies[key][t.key] = value.casefold() == t.expected.casefold()
    return {
        key: dict(
            core_correct=sum(scores.values()),
            attempted=len(scores),
            **{
                a: sum(all(scores[f"{w.number:02}/{a}/{v}"] for v in SIX) for w in worlds())
                for a in ("fixed_library", "supplied")
            },
        )
        for key, scores in replies.items()
    }


def single_link(p, gold, stats):
    facts = p.facts()
    for h, d in facts.items():
        omitted = p.change(h)
        alt = p.change(h, switch(one(d)))
        require(interpret(omitted) == "need " + h, "Omitted link not targeted")
        require(interpret(alt) != gold and alt.change(h) == omitted, "Unnecessary link")
        stats["opposite_completions"] += 1
    for bits in product((0, 1), repeat=len(facts)):
        change = p
        for h, bit in zip(sorted(facts), bits, strict=True):
            if bit:
                change = change.change(h, switch(one(facts[h])))
        require((interpret(change) == gold) == (sum(bits) % 2 == 0), "Unexpected composition")
        stats["orientation_checks"] += 1
    require(interpret(replace(p, lines=p.lines[::-1])) == gold, "Order dependence")
    stats["order_reversals"] += 1
    if "parallel" in facts:
        for h in ("parallel", "original"):
            other = p.change(h, voice(one(facts[h])))
            require(interpret(other) == gold, "Voice-dependent decision")
            stats["preserved_voice_rewrites"] += 1
            stats["position_wrong_on_rewrite"] += int(interpret(other, True) != gold)


def crossed(pages, keys, stats):
    role = "parallel" in pages[0].headings
    for theme, reverse in product(THEMES, (False, True)):
        for flip in (False, True) if role else (False,):
            views = [render(p, theme, flip, reverse) for p in pages]
            require([interpret(p) for p in views] == keys, "Wording changed meaning")
            stats["wording_turns"] += len(views)
            stats["wording_sets"] += 1
            stats["position_pass_wording"] += int([interpret(p, True) for p in views] == keys)
    if not role:
        return
    # Exhaust all voice/argument orders in both directions with both irrelevant edits per role cell.
    for first, last, swap_a, swap_b, reverse in product((0, 1), repeat=5):
        edited = []
        for p in pages[:5]:
            for h, swap, flip in (("original", swap_a, first), ("parallel", swap_b, last)):
                text = one(p.facts()[h])
                if swap:
                    text = switch(text)
                if flip:
                    text = voice(text)
                p = p.change(h, text)
            edited.append(p)
        ref = edited[0]
        if reverse:
            edited.append(replace(ref, lines=ref.lines[::-1]))
        else:
            lines = tuple(
                x if not x.startswith("Juniper parallel.") else "Juniper parallel. " + switch(x.split(". ", 1)[1])
                for x in ref.lines
            )
            require(lines != ref.lines, "Distractor missing")
            edited.append(replace(ref, lines=lines))
        answers = [interpret(p) for p in edited]
        require(
            answers[0] == answers[1] == answers[5]
            and answers[2] == answers[3] == answers[4]
            and answers[0] != answers[2],
            "Role intervention failed",
        )
        stats["fully_crossed_role_sets"] += 1
        stats["position_pass_role_cross"] += int([interpret(p, True) for p in edited] == answers)


def headings(v):
    return [r.partition(".")[0] for r in v.records]


def same_layout(x, y):
    return (x.visible, x.tokens, x.view.prompt, headings(x.view)) == (
        y.visible,
        y.tokens,
        y.view.prompt,
        headings(y.view),
    )


def verify(entries, tok):
    stats = Counter()
    by = {}
    require(len(entries) == 404, "Incomplete rehearsal")
    for t, d in entries:
        require(t.key not in by, "Duplicate")
        by[t.key] = d
        v = d.view
        require(d.supported is not False, "Preflight support lost")
        require(read(v.prompt, v.records) == reference(v) == t.expected, "Solver disagreement")
        require(len(tok.encode(" " + t.expected + "\n")) <= 16, "Reply over budget")
        require(d.calls <= 4 and d.tokens <= 96 and d.prompt_ids <= 1004, "Budget exceeded")
        stats["agreement"] += 1
        if t.variant in SIX:
            require(d.active_ids > 96, "Undersized challenge")
            single_link(parsed(v), t.expected, stats)
    layout = Counter()
    for w in worlds():
        require(len({len(tok.encode(" " + x)) for x in choices(w)}) == 1, "Unbalanced names")
        for a in ("fixed_library", "supplied"):
            group = [by[f"{w.number:02}/{a}/{k}"] for k in SIX]
            b = group[0]
            vv = [d.view for d in group]
            pp = list(map(parsed, vv))
            keys = list(map(interpret, pp))
            require(
                keys[0] == keys[1] == keys[5] and keys[2] == keys[3] == keys[4] and keys[0] != keys[2], "Edit failed"
            )
            require(
                group[2].prompt_ids == b.prompt_ids
                and group[1].packed_sha256 == b.packed_sha256 == group[2].packed_sha256,
                "Paraphrase or goal leak",
            )
            require(len(set(choices(w))) == 2 and set(keys) == set(choices(w)), "Unbalanced targets")
            for j in (3, 4, 5):
                require(b.view.prompt == vv[j].prompt, "Edited prompt")
                if j == 5 and reorder(w):
                    require(vv[j].records == b.view.records[::-1], "Order edit drift")
                else:
                    diff = [x.partition(".")[0] for x, y in zip(b.view.records, vv[j].records, strict=True) if x != y]
                    heading = {
                        3: w.title + " " + w.fields[0],
                        4: w.title + " " + w.fields[-1],
                        5: "Juniper " + w.fields[-1],
                    }[j]
                    require(diff == [heading], "Record edit drift")
            stats["paired_edits"] += 5
            stats["goal_pairs"] += 1
            stats["book_and_length_ceiling"] += bound(
                [(v.records, d.prompt_ids) for v, d in zip(vv, group, strict=True)], keys
            )
            stats["query_only_ceiling"] += bound([v.prompt for v in vv], keys)
            if a == "fixed_library":
                crossed(pp, keys, stats)
                layout[(w.op, keys[0] == choices(w)[0], reorder(w))] += 1

        def get(k):
            return by[f"{w.number:02}/fixed_library/{k}"]

        for x, y in (
            ("agreement", "conflict"),
            ("duplicate", "conflict"),
            ("search", "missing"),
            ("harmless", "missing"),
        ):
            left, right = get(x), get(y)
            require(same_layout(left, right), "Heading, order or length side channel")
            require(reference(left.view) != reference(right.view), "Uninformative pair")
            stats["metadata_matched_pairs"] += 1
            stats["header_only_pair_pass"] += int(
                all(by_header(parse_view(d.view.prompt, d.view.records)[0]) == reference(d.view) for d in (left, right))
            )
        for k in ("no_source", "decoy", "missing", "conflict", "scope"):
            v = get(k).view
            stats["header_only_original_80"] += int(by_header(parse_view(v.prompt, v.records)[0]) == reference(v))
        signal = [get(k) for k in ("signal_a", "signal_b")]
        x, y = signal
        require(
            x.packed_sha256 == y.packed_sha256 == get("search").packed_sha256
            and x.prompt_ids == y.prompt_ids
            and sum(a != b for a, b in zip(x.view.lamps, y.view.lamps, strict=True)) == 1
            and reference(x.view) != reference(y.view),
            "Signal pair drift",
        )
        stats["signal_pairs"] += 1
        stats["ignoring_signal_pair_pass"] += int(all(interpret(parsed(d.view)) == reference(d.view) for d in signal))
        if w.op == "perspective":
            b, f, r = [get(k) for k in ("search", "fact", "reality")]
            require(
                b.view.reality == f.view.reality != r.view.reality
                and b.packed_sha256 == r.packed_sha256
                and reference(r.view) == reference(b.view) != reference(f.view),
                "Perspective not identifiable",
            )
            stats["perspective_triples"] += 1
    require(len(layout) == 16 and set(layout.values()) == {1}, "Edit and response branch confounded")
    return dict(stats, shortcuts=legacy(entries))
