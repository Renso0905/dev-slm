"""Sample every realized lesson type and every declared level. All addresses are training or development."""

import argparse
import json
from collections import Counter
from pathlib import Path

from dev_slm.data.development_stream import collate
from dev_slm.data.events import channel, scene
from dev_slm.data.phase5b import twins
from dev_slm.data.worlds import DOMAINS, WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import DEPS, POOL, SKILLS, SOURCES, atomic, initial
from dev_slm.train.scenarios import CASES, advance_plan


def check(index, out):
    tok = DevelopmentalTokenizer.load(index / "index/tokenizer.json")
    domains = [s.noun for group in DOMAINS.values() for s in group]
    if len(domains) != len(set(domains)):
        raise ValueError("Domain reuse")
    seen = set()
    counts = Counter()
    for case in CASES:
        cursor = initial()
        for _ in range(3052):
            plan = advance_plan(cursor, case)
            for w in plan["windows"]:
                if w["skill"] is None:
                    continue
                key = tuple(
                    w[k]
                    for k in (
                        "skill",
                        "source",
                        "difficulty",
                        "layout",
                        "memory",
                        "delivered",
                        "fallback",
                        "preview",
                        "links",
                    )
                ) + (channel(w),)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    validate(w, tok, counts)
                except Exception:
                    print(case, key, w)
                    raise
        print(case, len(seen), flush=True)
    registry = json.loads(Path("configs/phase5b.json").read_bytes())
    matrix = []
    g = WorldGenerator(1701, "development")
    for i, name in enumerate(SKILLS):
        compatible = [s for s, pool in zip(SOURCES, POOL, strict=True) if i in pool]
        prior = None
        for d in range(3):
            probes = list(cases(g, i % 4, i, i, d, tok))
            if not probes or probes == prior:
                raise ValueError("Missing review progression " + name)
            prior = probes
            examples = []
            for layout in ("prefix_lm", "causal_ntp"):
                for memory in (True, False):
                    w = dict(
                        id=290000 + i,
                        skill=i,
                        source=compatible[0],
                        layout=layout,
                        memory=memory,
                        cursor=0,
                        retrieval=3,
                        difficulty=d,
                        delivered="emerging",
                    )
                    a = validate(w, tok, counts)
                    b = validate(dict(w, delivered="transfer"), tok, counts)
                    if (
                        a.book != b.book
                        or a.ids == b.ids
                        or [(e.answer, e.support) for e in a.events] != [(e.answer, e.support) for e in b.events]
                    ):
                        raise ValueError("Changed graph or unchanged transfer " + name)
                    if memory and layout == "prefix_lm":
                        for example in (a, b):
                            event = example.events[0]
                            examples.append(
                                tok.decode(
                                    list(example.ids[max(0, event.start - 55) : event.start + len(event.answer)])
                                )
                            )
            matrix.append(
                dict(
                    skill=name,
                    prerequisites=DEPS[i],
                    sources=compatible,
                    level=d,
                    operation=registry["levels"][i][d],
                    probes=len(probes),
                    examples=examples,
                )
            )
    atomic(out, dict(sampled_types=len(seen), counts=counts, matrix=matrix, domains=domains))


def validate(w, tok, counts):
    a = scene(w, tok)
    if a.fingerprint(w) != scene(w, tok).fingerprint(w):
        raise ValueError("Unstable adaptive rendering")
    p = collate([a.public(w)], tok)
    counts.update(twins(w, a, tok, p))
    counts["rendered"] += 1
    if a.events[0].kind == "action":
        if w["memory"]:
            manual = scene(w, tok, edit="manual")
            if manual.events[0].answer == a.events[0].answer:
                raise ValueError("Ignored rule")
            goal = scene(w, tok, edit="goal")
            if goal.events[0].answer != a.events[0].answer or a.book != goal.book:
                raise ValueError("Goal leakage")
            counts["manual_and_goal"] += 1
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.index, args.out)
