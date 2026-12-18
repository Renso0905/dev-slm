"""Scoped heading index for public manuals. The policy receives visible text only."""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from benchmark5o.access import ScopedLibrary
from dev_slm.memory.library import Read


@dataclass(frozen=True)
class Request:
    publication: str
    headings: tuple[str, ...]

    @classmethod
    def parse(cls, prompt):
        lines = prompt.splitlines()
        if len(lines) < 3:
            raise ValueError("Malformed public request")
        title, sep, _ = lines[-2].partition(". ")
        fields = [line[10:-1] for line in lines if line.startswith("Sections: ") and line.endswith(".")]
        if not sep or not title or len(fields) != 1 or lines[-1] != "Reply:":
            raise ValueError("Malformed public request")
        sections = tuple(sorted(fields[0].casefold().split(", ")))
        if not 1 <= len(sections) <= 3 or len(set(sections)) != len(sections) or not all(sections):
            raise ValueError("Expected one to three distinct visible sections")
        return cls(title.casefold(), sections)


def separate(text):
    header, sep, body = text.partition(". ")
    title, _, section = header.rpartition(" ")
    return (title.casefold(), section.casefold()), body if sep else ""


def terms(body):
    return frozenset(re.findall(r"[^\W\d_]+", body.casefold()))


def display(item):
    # Stable for conflicting accounts, irrelevant edits and changes in the order of publication.
    text = item.record.text
    header, body = separate(text)
    return header, len(body.split()), len(item.ids), text


def index(rows):
    """Index only authorized spans. Term counts are computed after exact content deduplication."""
    postings = defaultdict(list)
    frequencies = Counter()
    seen = set()
    for row in rows:
        if row["hash"] in seen:
            continue
        seen.add(row["hash"])
        text = json.loads(row["payload"])["text"]
        (title, section), body = separate(text)
        if not title or not section or not body:
            continue
        words = terms(body)
        postings[section].append((title, words, row))
        frequencies.update(words)
    for section, items in postings.items():
        # Discount boilerplate. Never rank by insertion order, record key, version or answer.
        postings[section] = sorted(
            ((-sum(1 / frequencies[w] for w in sorted(words)), row["hash"], title, row) for title, words, row in items)
        )
    return postings


def shortlist(postings, req, section):
    if section is None:
        ranked = sorted(item for field in req.headings for item in postings[field] if item[2] != req.publication)
    else:
        ranked = [item for item in postings[section] if item[2] == req.publication]
    return ranked[:8]


def pack(candidates, req, budget):
    """Multiple-choice knapsack over whole spans, with one coverage bit per requested heading."""
    # A rare shared term can connect two headings. Broad boilerplate does not identify a link.
    uses = defaultdict(list)
    for _, hit in candidates:
        (title, section), body = separate(hit.record.text)
        if title == req.publication:
            for w in terms(body):
                uses[w].append(section)
    links = {w for w, fields in uses.items() if len(fields) <= 3 and len(set(fields)) > 1}
    states = {(0, 0): (0.0, ())}
    for i, (score, hit) in enumerate(candidates):
        (title, section), body = separate(hit.record.text)
        bit = 1 << req.headings.index(section) if title == req.publication else 0
        gain = score + 6 * len(terms(body) & links) if bit else score * 0.55
        for (cost, mask), (value, selected) in tuple(states.items()):
            n = cost + len(hit.ids)
            if n > budget:
                continue
            key = (n, mask | bit)
            # Reward one representative of each section first, then distinctive corroboration and contrasts.
            proposal = (value + gain, selected + (i,))
            if key not in states or proposal[0] > states[key][0]:
                states[key] = proposal
    best = max(states, key=lambda k: (k[1].bit_count(), states[k][0], -k[0]))
    return tuple(sorted((candidates[i][1] for i in states[best][1]), key=display))


class WorkingLibrary(ScopedLibrary):
    def __init__(self, tok, prompt):
        self.request = Request.parse(prompt)
        super().__init__(tok)

    def read(self, scope, query, *, calls=4, budget=96, exclude=()):
        req = self.request
        if (
            type(calls) is not int
            or type(budget) is not int
            or not 1 <= calls <= 4
            or not 1 <= budget <= 96
            or query.partition(". ")[0].casefold() != req.publication
        ):
            raise ValueError("Bad public query or budget")
        revision = self.revision
        where, args = self._where(scope)
        postings = index(self.db.execute("SELECT * FROM spans s WHERE " + where, args))
        blocked = set(exclude)
        pool = []
        trace = []
        for section in (*req.headings, None)[:calls]:
            offered = []
            for penalty, _, _, row in shortlist(postings, req, section):
                hit = self._hit(row, scope)
                if hit.ids not in blocked:
                    blocked.add(hit.ids)
                    pool.append((-penalty, hit))
                    offered.append(hit.record.uid)
            hits = pack(pool, req, budget)
            trace.append(
                dict(
                    query=[req.publication, section],
                    candidates=offered,
                    selected=[h.record.uid for h in hits],
                    tokens=sum(len(h.ids) for h in hits),
                )
            )
        if self.revision != revision:
            raise ValueError("Catalog changed during search")
        return Read(scope, revision, hits, tuple(trace), "call_limit" if len(trace) == calls else "exhausted")
