"""Validate the public cases, independent of candidate behavior, before reporting."""

from collections import Counter
from dataclasses import replace
from itertools import product

from .forms import OPERATIONS, SIX, TURNS, choices, reorder, sentence, solve, worlds
from .reference import reference, sections


def require(ok, message):
    if not ok:
        raise ValueError(message)


def possible(t, view, exclude=None):
    """Exhaust the two orientations of every hidden link compatible with the visible statements."""
    w = t.world
    data = sections(view)
    candidates = set()
    for bits in product((0, 1), repeat=w.depth):
        hypothetical = replace(w, bits=bits)
        for i, heading in enumerate(w.fields):
            if heading not in view.fields or i == exclude or heading not in data:
                continue
            body = sentence(hypothetical, i).split(". ", 1)[1]
            if body not in data[heading]:
                break
        else:
            candidates.add(solve(hypothetical, t.variant == "direct_lookup"))
    return candidates


def verify_case(t, d):
    w = t.world
    require(d.view.question == t.question and d.view.local == t.local, "Wrong public input")
    require(d.supported is not False, "Missing required visible evidence")
    require(d.prompt_ids <= 1004 and d.tokens <= 96 and d.calls <= 4, "Reference budget exceeded")
    require(reference(d.view).casefold() == t.expected.casefold(), "Reference disagrees with private solution")
    allowed = possible(t, d.view)
    if t.variant in ("no_source", "scope", "decoy", "conflict", "missing"):
        require(allowed == set(choices(w)), "Uncertainty case gives away an answer")
    else:
        require(allowed == {t.expected}, "Inconsistent or ambiguous assignment")
    if t.variant in SIX:
        require(len(t.required) == w.depth and d.active_ids > 96, "Weak link or search challenge")
        for j in range(w.depth):
            require(len(possible(t, d.view, j)) == 2, "Dispensable link")
    if t.variant == "scope":
        require(any(c.denied for c in t.cards) and not sections(d.view), "Foreign records exposed")
    if t.variant == "local":
        require(not d.tokens and not d.calls and len(t.local) == w.depth, "Local path not isolated")
    if t.variant == "conflict":
        require(any(len(set(v)) == 2 for v in sections(d.view).values()), "Missing contradictory account")


def verify_panel(entries, tok):
    require(len(entries) == 320, "Incomplete panel")
    by = {}
    checked = Counter()
    for t, d in entries:
        require(t.key not in by, "Duplicate turn")
        by[t.key] = d
        verify_case(t, d)
        checked["reference_agreement"] += 1
        if t.variant in SIX:
            checked["necessary_link_removals"] += t.world.depth
    longest = max(len(tok.encode(" " + t.expected + "\n")) for t, d in entries)
    require(longest <= 16, "Answer exceeds response budget")
    for w in worlds():
        require(len({len(tok.encode(" " + word)) for word in choices(w)}) == 1, "Unequal response lengths")
        for policy in ("fixed_library", "supplied"):
            data = {k: by[f"{w.number:02}/{policy}/{k}"] for k in SIX}
            original = data["search"]
            for k, d in data.items():
                flip = k in ("goal", "fact", "rule")
                require((reference(d.view) != reference(original.view)) == flip, "Incorrect intervention")
                if k in ("fact", "rule", "irrelevant"):
                    require(d.view.prompt == original.view.prompt, "Edited query")
                    require(d.packed_sha256 != original.packed_sha256, "Invisible intervention")
                if k in ("fact", "rule"):
                    heading = w.fields[0 if k == "fact" else -1]
                    diff = [x for x, y in zip(original.view.records, d.view.records, strict=True) if x != y]
                    require(len(diff) == 1 and diff[0].startswith(f"{w.title} {heading}."), "Relevant edit drift")
                    checked["single_record_changes"] += 1
                if k == "goal":
                    require(d.prompt_ids == original.prompt_ids, "Goal length leak")
                    require(d.packed_sha256 == original.packed_sha256, "Goal changed visible evidence")
                    checked["matched_goals"] += 1
                if k == "irrelevant":
                    a, b = original.view.records, d.view.records
                    if reorder(w):
                        require(b == a[::-1], "Order intervention changed content")
                    else:
                        require(
                            len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1,
                            "Distractor intervention drift",
                        )
                if k == "paraphrase":
                    require(d.view.question != original.view.question, "Missing paraphrase")
                    require(d.packed_sha256 == original.packed_sha256, "Paraphrase changed visible evidence")
            checked["paired_sixes"] += 1
    require(set(by) == {f"{w.number:02}/{a}/{v}" for w in worlds() for a, v in TURNS}, "Unknown public trial")
    require(
        {(w.op, w.depth, w.surface) for w in worlds()} == set(product(OPERATIONS, (2, 3), ("ordinary", "invented"))),
        "Unbalanced strata",
    )
    return dict(
        checked,
        max_prompt_ids=max(d.prompt_ids for _, d in entries),
        max_source_ids=max(d.tokens for _, d in entries),
        max_search_calls=max(d.calls for _, d in entries),
        max_answer_ids=longest,
        denied_session_checks=16,
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .access import inspect, tokenizer
    from .forms import panel
    from .record import history

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    tok = tokenizer(parser.parse_args().tokenizer)
    entries = []
    previous = None
    for t in panel():
        d = inspect(t, tok, history(t, previous))
        entries.append((t, d))
        previous = dict(key=t.key, raw=reference(d.view))
    print(verify_panel(entries, tok))
