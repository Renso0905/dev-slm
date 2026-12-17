"""Run the independent schedule and alias controls on a local candidate. No learner."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from test_phase5d import levels

from dev_slm.data.corpus import PackedCorpus, lines
from dev_slm.data.development_stream import collate
from dev_slm.data.events import channel, scene
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import REVIEWS, selected
from dev_slm.train.scenarios import advance_plan, initial


def audit(root):
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    corpus = PackedCorpus(root, tok)
    counts = Counter()
    for shard in range(6):
        for row in lines(root / f"worlds/{shard}.jsonl"):
            w = row["window"]
            if row["split"] != "train" or w["skill"] != 12:
                continue
            if w.get("fallback") and not w.get("preview"):
                counts["single"] += 1
                continue
            demos = []
            rules = {}
            for text in row["text"].splitlines():
                trial = re.match(r"^(?:Trial \| |Under )(\w+) then (\w+)", text)
                if trial:
                    first, second = trial.groups()
                    given, answer = re.findall(r"\b([2-7]) steps", text)
                    guess = next(v for v in demos[-2:] if v != given)
                    assert given == rules[first] and answer == rules[second]
                    counts["two"] += 1
                    counts["shortcut"] += int(guess == answer)
                    counts["same"] += int(first == second)
                    counts[w["layout"]] += 1
                    break
                for match in (
                    r"tried (\w+) and moved (\d) steps",
                    r"Move \d+ \| (\w+) \| (\d) steps",
                    r"slid (\d) steps when \w+ called (\w+)",
                ):
                    m = re.search(match, text)
                    if m:
                        a, b = m.groups()
                        if a.isdigit():
                            a, b = b, a
                        assert rules.setdefault(a, b) == b
                        demos.append(b)
                        break
            else:
                raise ValueError("Unparsed episode")
    assert counts["two"] == json.loads((root / "audit/events.json").read_bytes())["totals"]["two_operators"]
    assert 0.45 <= counts["shortcut"] / counts["two"] <= 0.55
    print(counts, flush=True)
    s = initial()
    history = []
    aliases = Counter()
    for u in range(1, 3053):
        plan = advance_plan(s, "pass")
        if u in REVIEWS and 12 in selected(u):
            k = s["skills"][12]
            history.append([u, k["difficulty"], k["reason"]])
        for w in plan["windows"]:
            if w["skill"] != 2 or w["difficulty"] != 2 or channel(w) != "book":
                continue
            row = corpus.observe(w, tok)
            other = scene(w, tok, edit="alias").public(w)
            a, b = row.events[0], other.events[0]
            assert a.answer != b.answer and row.ids[: a.start] == other.ids[: b.start]
            assert len(a.support) == len(b.support) == 2
            assert [r.key for r in row.book.records if r not in other.book.records] == ["alias"]
            for item in (row, other):
                ev = item.events[0]
                prior = tok.decode(list(item.ids[: ev.start]))
                assert "filed under" not in prior
                title = next(r.text.partition(":")[0] for r in item.book.records if r.uid == ev.support[0])
                assert title not in prior
                trace = []
                collate([item], tok, audit=trace)
                assert trace[0][0]["sufficient"] and trace[0][0]["copy"]
            aliases[w["layout"]] += 1
    assert min(aliases["prefix_lm"], aliases["causal_ntp"]) >= 64
    print(aliases, history, flush=True)
    perfect = levels()
    singles = 0
    for u in REVIEWS:
        for i in selected(u):
            weak = levels((i, u))
            assert all(a["difficulty"] >= b["difficulty"] for a, b in zip(perfect, weak, strict=True))
            assert all(len(a["baselines"]) >= len(b["baselines"]) for a, b in zip(perfect, weak, strict=True))
            singles += 1
    assert len(perfect[12]["baselines"]) == 3
    return dict(release=corpus.digest, conventions=counts, aliases=aliases, acquisition=history, single_misses=singles)


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
