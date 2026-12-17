"""Audit the five shortcut responders against public evidence. No learner or private probe keys."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from dev_slm.eval.development_review import measure
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import SKILLS, seed


class Control:
    def __init__(self, tok, blind):
        self.tokenizer = tok
        self.blind = blind
        self.coverage = Counter()

    def respond(self, prompt, manager, read):
        q = prompt.splitlines()[-2].lower()
        ctx = prompt.split("Give one answer.")[0]
        facts = [h.record.text.rstrip(".").split() for h in read.hits]
        w = ctx.split()
        self.coverage["requests"] += 1
        value = self.solve(q, ctx, w, facts)
        if value is None:
            self.coverage["unparsed"] += 1
        return value or "unknown", []

    def solve(self, q, ctx, w, facts):
        if "apply " in q:
            left, right = q.split("apply ")[1].split(".")[0].split(" then ")
            if self.blind:
                delta = int(w[3].rstrip(".")) - int(w[1])
                return str(6 + (delta if w[0] == left else -delta))
            add = q.split(" adds a fixed")[0].split()[-1]
            rules = {}
            for op, x, y in re.findall(r"(\w+) (\d+) gives (\d+)", ctx):
                rules[op] = int(y) + (-int(x) if op == add else int(x))
            value = 6
            for op in (left, right):
                if op not in rules:
                    return "unknown"
                value = rules[op] + (value if op == add else -value)
            return str(value)
        if "end tag" in q:
            down = "ranks below" in q
            if self.blind:
                a = {r[0] for r in facts}
                b = {r[-1] for r in facts}
                endpoints = b - a if down else a - b
                return next(iter(endpoints)) if len(endpoints) == 1 else "unknown"
            anchor = q.split("?")[0].split()[-1]
            graph = {r[0 if down else -1]: r[-1 if down else 0] for r in facts}
            for _ in range(len(facts)):
                if anchor not in graph:
                    break
                anchor = graph[anchor]
            return anchor
        if "keep?" in q:
            who = q.split()[-2]
            return next((r[-1] for r in facts if r[0] == who), "unknown")
        if "stone" in ctx:
            table = dict(re.findall(r"The (\w+) stone is called (\w+)", ctx))
            if "striped or plain" in q:
                who = q.split()[-4]
                return "plain" if self.blind else {v: k for k, v in table.items()}[who]
            return w[5].rstrip(".") if self.blind else table[q.split()[-2]]
        if "beads" in q:
            if self.blind:
                return w[0 if "more" in q else 4]
            xs = sorted((int(n), name) for name, n in re.findall(r"(\w+) has (\d+) beads", ctx))
            return xs[int("more" in q)][1]
        if "middle distance" in q:
            xs = sorted((int(n), name) for name, n in re.findall(r"(\w+) walked (\d+)", ctx))
            return w[8] if self.blind else xs[1][1]
        if "piece wins" in q:
            if self.blind:
                return w[0 if "lighter" in ctx else 5]
            xs = sorted((int(n), name) for name, n in re.findall(r"(\w+) weighs (\d+)", ctx))
            return xs[int("heavier" in ctx)][1]
        if "piece means go" in q:
            if self.blind:
                return w[0 if "exchange" in ctx else 3]
            table = {col: n for n, col in re.findall(r"(\w+) is (\w+)", ctx)}
            cue = "wait" if "exchange" in ctx else "go"
            return table[re.search(r"(\w+) means " + cue, ctx)[1]]
        if any(x in q for x in ("walked farther", "arrived earlier", "who carries the key", "the same as", "outrank ")):
            return "unknown"
        return None


def run(tok, n):
    result = {}
    for i in (12, 6, 2, 3, 4):
        for d in range(3):
            pair = {}
            for blind in (True, False):
                reader = Control(tok, blind)
                m = measure(reader, seed("new", i, d), i, d, n)
                pair["shortcut" if blind else "evidence"] = dict(
                    names=m["names"], wording=m["wording"], coverage=reader.coverage
                )
            print(i, d, pair, flush=True)
            result[f"{SKILLS[i]}/{d}"] = pair
    for pair in result.values():
        for key in ("names", "wording"):
            assert pair["evidence"][key] == [n, n] and pair["shortcut"][key][0] < 0.7 * n
        assert all(not r["coverage"]["unparsed"] for r in pair.values())
    return result


if __name__ == "__main__":
    data = run(DevelopmentalTokenizer.load(Path(sys.argv[1]) / "index/tokenizer.json"), 64)
    from dev_slm.data.corpus import sha

    result = dict(release=sha(Path(sys.argv[1]) / "manifest.json"), controls=data)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
