"""Exploratory policy comparison on retired questions. The 5O reader remains unchanged."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from benchmark5o.access import ScopedLibrary, deliver
from benchmark5o.forms import SIX, period, worlds
from benchmark5o.language import reference
from benchmark_v2.access import tokenizer
from benchmark_v2.forms import Card
from benchmark_v2.record import digest, sha
from challenge5n.probes import require

from .pressure import make_case

POLICIES = ("fixed", "sections", "dated")
CASES = ("original", "topic_first", "topic_last", "named_sections", "same_month")
CROWDED = CASES[-2:]


class SectionQuery(ScopedLibrary):
    def __init__(self, tok, prompt, dated=False):
        super().__init__(tok)
        (headings,) = [line for line in prompt.splitlines() if line.startswith("Sections: ")]
        self.extra = headings.removeprefix("Sections: ").replace(",", " ").strip(".")

        if dated:
            self.extra += " " + prompt.split()[2]

    def read(self, scope, query, **options):
        return super().read(scope, query + " " + self.extra, **options)


def compare_case(t, tok):
    with ScopedLibrary(tok) as mgr:
        old, _ = deliver(t, tok, mgr)
    with SectionQuery(tok, old.view.prompt) as mgr:
        new, _ = deliver(t, tok, mgr)
    require(old.view.prompt == new.view.prompt, "Question changed")
    with SectionQuery(tok, old.view.prompt, dated=True) as mgr:
        dated, _ = deliver(t, tok, mgr)
    require(dated.view.prompt == old.view.prompt, "Prompt drift")
    return old, new, dated


def run(tok):
    rows = []
    for name in CASES:
        for w in worlds():
            for v in SIX:
                t = make_case(w, v, "original" if name in CROWDED else name)
                if name in CROWDED:
                    # An adversarial filing case. These concern different people, and are not primary test items.
                    stamp = period(w) + " " if name == "same_month" else ""
                    extras = tuple(
                        Card(f"memo{i}", f"{w.title} {w.fields[i % w.depth]}. {stamp}Staff notice number {i}.")
                        for i in range(12)
                    )
                    t = replace(t, cards=extras + t.cards)
                for policy, d in zip(POLICIES, compare_case(t, tok), strict=True):
                    require(d.tokens <= 96 and d.calls <= 4, "Budget drift")
                    rows.append(
                        dict(
                            policy=policy,
                            condition=name,
                            key=t.key,
                            visible=d.supported,
                            calls=d.calls,
                            tokens=d.tokens,
                            pack=d.packed_sha256,
                            prompt=digest(d.view.prompt),
                            correct=reference(d.view) == t.expected if name not in CROWDED else None,
                        )
                    )
        print(name, flush=True)
    return dict(source=sha(Path(__file__)), rows=rows)


def summarize(data, pressure):
    require(data["source"] == sha(Path(__file__)), "Query code drift")
    rows = data["rows"]
    expected = {f"{w.number:02}/fixed_library/{v}" for w in worlds() for v in SIX}
    conditions = CASES
    require(len(rows) == len(conditions) * len(POLICIES) * len(expected), "Incomplete experiment")
    result = {}
    for name in conditions:
        scores = {}
        for policy in POLICIES:
            group = {r["key"]: r for r in rows if r["policy"] == policy and r["condition"] == name}
            require(set(group) == expected, "Unpaired search rows")
            require(
                all(
                    type(r["visible"]) is bool and 1 <= r["calls"] <= 4 and 0 <= r["tokens"] <= 96
                    for r in group.values()
                ),
                "Invalid exposure",
            )
            if policy == "fixed":
                original = group
                if name not in CROWDED:
                    for first in pressure["measurements"][name]:
                        r = group[first["key"]]
                        require(
                            (r["visible"], r["correct"]) == (first["supported"], first["correct"]), "Baseline drift"
                        )
            else:
                require(all(group[k]["prompt"] == original[k]["prompt"] for k in expected), "Unpaired prompts")

            def total(field):
                return sum(all(group[f"{w.number:02}/fixed_library/{v}"][field] for v in SIX) for w in worlds())

            scores[policy] = dict(
                supported_turns=sum(r["visible"] for r in group.values()),
                supported_sixes=total("visible"),
                correct_sixes=total("correct") if name not in CROWDED else None,
                calls=sum(r["calls"] for r in group.values()),
                tokens=sum(r["tokens"] for r in group.values()),
                changed_goal_pools=sum(
                    group[f"{w.number:02}/fixed_library/search"]["pack"]
                    != group[f"{w.number:02}/fixed_library/goal"]["pack"]
                    for w in worlds()
                ),
            )
        result[name] = scores
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    data = run(tokenizer(args.tokenizer))
    print(summarize(data, json.loads((args.root / "pressure.json").read_bytes())))
    with (args.root / "comparison.json").open("x") as f:
        json.dump(data, f, sort_keys=True)
