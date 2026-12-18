"""Independent interpretation of public text. No dependency on any 5M code, keys or world objects."""

import re
from collections import defaultdict
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Page:
    title: str
    question: str
    headings: tuple[str, ...]
    lines: tuple[str, ...]

    def facts(self):
        data = defaultdict(set)
        for line in self.lines:
            h, body = line.split(". ", 1) if ". " in line else ("", "")
            if h.startswith(self.title + " ") and h.split()[-1] in self.headings:
                data[h.split()[-1]].add(body)
        return data

    def change(self, heading, body=None):
        prefix = self.title + " " + heading + ". "
        return replace(
            self,
            lines=tuple(
                x if not x.startswith(prefix) else prefix + body for x in self.lines if body or not x.startswith(prefix)
            ),
        )


def pages(markdown):
    # Read only the fenced observations. Ignore all score tables.
    blocks = re.findall(r"^```text\n(.*?)\n```$", markdown, re.M | re.S)
    for block in blocks:
        lines = block.splitlines()
        end = lines.index("Reply:")
        title, q = lines[end - 1].split(". ", 1)
        headings = next(x[10:-1] for x in lines if x.startswith("Sections: ")).split(", ")
        local = [x for x in lines[: end - 1] if x.startswith(title + " ")]
        yield Page(title, q, tuple(headings), tuple(local + lines[end + 1 :]))


def edges(body):
    return [(x.split()[0], x.split()[-1]) for x in body[:-1].split(". ")]


def switch(body):
    """Counterfactual with both endpoints present. Change one relation, not the subject list."""
    if body.startswith("Token table "):
        return body.replace("matches", "opposes") if " matches " in body else body.replace("opposes", "matches")
    statements = [x.split() for x in body[:-1].split(". ")]
    a = statements[0]
    if len(statements) == 1:
        a[0], a[-1] = a[-1], a[0]
    else:
        b = statements[1]
        j = 1 if a[1] in ("wins", "loses") else -1
        a[j], b[j] = b[j], a[j]
    return ". ".join(" ".join(s) for s in statements) + "."


def voice(body):
    a, b = edges(body)[0]
    return f"{b} learned from {a}." if " taught " in body else f"{b} taught {a}."


def one(values):
    if len(values) != 1:
        raise ValueError("Expected one grounded result")
    return next(iter(values))


def answer(page, position=False):
    data = page.facts()
    if not data:
        return "unknown"
    if any(len(d) > 1 for d in data.values()):
        return "conflict"
    gap = set(page.headings) - data.keys()
    if gap:
        return "need " + one(gap) if len(gap) == 1 else "unknown"
    facts = {h: one(v) for h, v in data.items()}
    query = set(re.findall(r"[a-zA-Z]+", page.question))
    if "contest" in facts:
        # Propagate whole outcome tables from the anchor, then ask for a matching token.
        table = {}
        for row in facts.pop("contest")[:-1].split(". "):
            name, outcome, *_, place = row.split()
            table.setdefault(place, {})[name] = outcome
        for _ in range(len(facts)):
            for text in facts.values():
                _, _, dest, link, src = text[:-1].split()
                if src in table:
                    table[dest] = {
                        n: ("loses" if value == "wins" else "wins") if link == "opposes" and not position else value
                        for n, value in table[src].items()
                    }
        at = one(query.intersection(table))
        return one({k for k, v in table[at].items() if v in query})
    if "original" in facts:
        roles = {}
        for h in ("original", "parallel"):
            if h not in facts:
                continue
            pair = edges(facts[h])[0]
            # The shortcut assumes opposing voices on the two pages and ignores the verbs.
            reverse = (
                (h == "parallel")
                if position
                else any(
                    f" {verb} " in facts[h]
                    for verb in ("learned from", "trained under", "followed", "acted for", "studied under")
                )
            )
            roles[h] = pair[::-1] if reverse else pair
        if "parallel" not in roles:
            return roles["original"][0]
        aliases = dict(edges(facts["alias"])) if "alias" in facts else {x: x for x in roles["original"]}
        who = aliases[one(query.intersection(aliases))]
        return dict(zip(roles["original"], roles["parallel"], strict=True))[who]
    # Unique path from the explicitly requested source to a sink, independent of section order.
    graph = dict(edge for text in facts.values() for edge in edges(text))
    start = one(query.intersection(graph.keys() - set(graph.values())))
    for _ in facts:
        start = graph[start]
    if start in graph:
        raise ValueError("Cycle")
    return start
