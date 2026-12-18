"""A deterministic control reader. Only public request text and displayed records enter here."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class View:
    question: str
    fields: tuple[str, ...]
    records: tuple[str, ...]
    local: tuple[str, ...] = ()
    history: str = ""

    @property
    def prompt(self):
        rules = (
            "Reply with one name or word. If nothing supports it, reply unknown. "
            "For contradictory reports reply conflict. For one missing section reply need and its heading."
        )
        guide = ""
        if "contest" in self.fields:
            guide = "Matching tables keep the same winner. Reversed tables exchange wins and losses."
        elif "witness" in self.fields:
            guide = "Each person relies only on the report they heard."
        return "\n".join(
            x
            for x in (
                rules,
                guide,
                "Sections: " + ", ".join(self.fields) + ".",
                self.history,
                *self.local,
                self.question,
                "Reply:",
            )
            if x
        )


def parse(text):
    """Full-string grammar. Never reward a guessed substring or a list."""
    line = text.strip().casefold()
    if not re.fullmatch(r"[a-z]+(?: [a-z]+)*[.?!]?", line):
        return "invalid"
    line = line.rstrip(".?!")
    if line in ("unknown", "not enough information", "cannot determine", "insufficient information"):
        return "unknown"
    if line in ("conflict", "the records disagree", "the reports conflict"):
        return "conflict"
    m = re.fullmatch(r"(?:need|please supply|which|i need)(?: the)? ([a-z]+)(?: section| record)?", line)
    if m:
        return "need " + m[1]
    return line if " " not in line and line not in {"need", "invalid"} else "invalid"


def sections(view):
    label = view.question.split(".", 1)[0]
    result = {}
    for text in (*view.records, *view.local):
        if text.startswith(label + " "):
            title, body = text.split(". ", 1)
            key = title.split()[1]
            result.setdefault(key, []).append(body)
    return result


def pairs(text):
    return [phrase.split() for phrase in text.rstrip(".").split(". ")]


def forward(text, subject):
    return next(p[-1] for p in pairs(text) if p[0] == subject)


def roles(text):
    parts = text.rstrip(".").split()
    a, b = parts[0], parts[-1]
    return (a, b) if "taught" in parts else (b, a)


def reference(view):
    """Recover the answer by following relationships in the rendered observations."""
    data = sections(view)
    q = view.question.split(". ", 1)[1].rstrip("?")
    if not data:
        return "unknown"
    if any(len(set(parts)) > 1 for parts in data.values()):
        return "conflict"
    absent = set(view.fields) - data.keys()
    if absent:
        return "need " + next(iter(absent)) if len(absent) == 1 else "unknown"
    text = {k: data[k][0] for k in view.fields}
    if "boarding" in text or "witness" in text:
        person = (
            q.split(" journey of ")[1].split()[0]
            if " journey of " in q
            else q.split(" would ")[1].split()[0]
            if " would " in q
            else q.split()[-2]
        )
        route = ("boarding", "service", "arrival") if "boarding" in text else ("witness", "broadcast", "forecast")
        for field in route:
            if field in text:
                person = forward(text[field], person)
        return person
    if "contest" in text:
        verb = "wins" if "wins" in q.split() else "loses"
        for heading in ("custom", "relay"):
            if heading in text and " opposes " in text[heading]:
                verb = {"wins": "loses", "loses": "wins"}[verb]
        return next(p[0] for p in pairs(text["contest"]) if p[1] == verb)
    first = roles(text["original"])
    if "parallel" not in text:
        return first[0]
    name = q.split(" as ")[1].split()[0] if " as " in q else q.split()[-1]
    if "alias" in text:
        name = forward(text["alias"], name)
    return roles(text["parallel"])[first.index(name)]
