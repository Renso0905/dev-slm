"""Fixed subject-linked lookup for crowded public catalogs. No labels or model calls."""

import json
import re
from collections import Counter

from dev_slm.memory.library import Read

from .search import WorkingLibrary, index, pack, separate, shortlist


def words(body):
    return frozenset(re.findall(r"[^\W_]+", body.casefold()))


class LinkedLibrary(WorkingLibrary):
    """Choose the next heading by rare visible terms, then expand from a returned span."""

    def read(self, scope, query, *, calls=4, budget=96, exclude=()):
        req = self.request
        title, _, question = query.partition(". ")
        if (
            type(calls) is not int
            or type(budget) is not int
            or not 1 <= calls <= 4
            or not 1 <= budget <= 96
            or title.casefold() != req.publication
        ):
            raise ValueError("Bad query or budget")
        revision = self.revision
        where, args = self._where(scope)
        postings = index(self.db.execute("SELECT * FROM spans s WHERE " + where, args))
        vocabulary = {}
        frequencies = Counter()
        for heading in req.headings:
            for _, key, name, row in postings[heading]:
                if name == req.publication:
                    vocabulary[key] = words(separate(json.loads(row["payload"])["text"])[1])
                    frequencies.update(vocabulary[key])
        focus = words(question)
        blocked = set(exclude)
        pool = []
        trace = []
        remaining = set(req.headings)
        for _ in range(min(calls, len(remaining) + 1)):
            matches = []
            if remaining:
                for heading in sorted(remaining):
                    for penalty, key, name, row in postings[heading]:
                        if name != req.publication:
                            continue
                        overlap = focus & vocabulary[key]
                        bonus = sum(1 / frequencies[w] for w in sorted(overlap) if frequencies[w] <= 3)
                        matches.append((-bonus, penalty, key, heading, row))
                matches.sort()
                section = matches[0][3] if matches else min(remaining)
                matches = [m for m in matches if m[3] == section][:8]
                remaining.remove(section)
            else:
                section = None
                matches = [(0, p, k, section, row) for p, k, _, row in shortlist(postings, req, None)]
            offered = []
            next_focus = frozenset()
            for overlap, penalty, key, _, row in matches:
                h = self._hit(row, scope)
                if h.ids in blocked:
                    continue
                blocked.add(h.ids)
                if not offered and section is not None:
                    next_focus = vocabulary[key]
                offered.append(h.record.uid)
                pool.append((-penalty - 64 * overlap, h))
            hits = pack(pool, req, budget)
            trace.append(
                dict(
                    query=[req.publication, section, sorted(focus)],
                    candidates=offered,
                    selected=[h.record.uid for h in hits],
                    tokens=sum(len(h.ids) for h in hits),
                )
            )
            focus = next_focus
        if self.revision != revision:
            raise ValueError("Catalog changed during lookup")
        return Read(scope, revision, hits, tuple(trace), "call_limit" if len(trace) == calls else "exhausted")
