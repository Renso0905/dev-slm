"""Interpret only the rendered 5O prompt and records. No form, key or answer code."""

import re
from dataclasses import replace

from challenge5n.reader import Page, answer, one


def parse_view(prompt, records):
    lines = prompt.splitlines()
    date = lines[0].split()[2]
    heading = next(x for x in lines if x.startswith("Sections: "))
    fields = tuple(heading[10:-1].split(", "))
    title, q = lines[-2].split(". ", 1)
    local = [x for x in lines[:-2] if x.startswith(title + " ")]
    signals = re.findall(r"(?:Left|Right) light (\w+)\.", prompt.split("Previous request:")[0])
    return Page(title, q, fields, tuple((*records, *local))), date, signals


def grounded(page, date):
    # Extract the selected month's statements independently. Ignore other publication names.
    current = []
    for line in page.lines:
        head, _, text = line.partition(". ")
        first, _, body = text.partition(" ")
        if first != date:
            continue
        if body.startswith("Also "):
            body = body[5:]
        current.append(head + ". " + body)
    return replace(page, lines=tuple(current))


def interpret(page, position=False):
    data = page.facts()
    if position or not data or any(len(v) != 1 for v in data.values()) or set(data) != set(page.headings):
        return answer(page, position=position)
    # For a negative statement remove the named service/report from both possible choices.
    for key in ("boarding", "witness"):
        if key not in data:
            continue
        claim = one(data[key])
        if " missed " in claim or " refused " in claim:
            rows = [r.split() for r in claim[:-1].split(". ")]
            options = {r[-1] for r in rows}
            pairs = [r[0] + " links " + one(options - {r[-1]}) for r in rows]
            page = page.change(key, ". ".join(pairs) + ".")
    return answer(page)


def read(prompt, records, position=False):
    page, date, signals = parse_view(prompt, records)
    effective = grounded(page, date)
    value = interpret(effective, position)
    if signals and len(set(signals)) == 2:
        evidence = effective.facts()
        if "contest" in evidence:
            options = {r.split()[0] for r in one(evidence["contest"])[:-1].split(". ")}
        elif "parallel" in evidence:
            parts = one(evidence["parallel"])[:-1].split()
            options = {parts[0], parts[-1]}
        else:
            last = "arrival" if "arrival" in evidence else "forecast"
            options = {r.split()[-1] for r in one(evidence[last])[:-1].split(". ")}
        return one(options - {value})
    return value
