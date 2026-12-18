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


def lesson_checks(tok):
    """Separate training-namespace twins. Never sample these synthetic addresses."""
    from dev_slm.train.development import POOL, SKILLS, SOURCES

    result = {}
    for i, skill in enumerate(SKILLS):
        sources = [s for s, pool in zip(SOURCES, POOL, strict=True) if i in pool]
        for d in range(3):
            counts = Counter()
            for j in range(64):
                w = dict(
                    id=500000 + 10000 * i + 100 * d + j,
                    cursor=j,
                    source=sources[j % len(sources)],
                    skill=i,
                    layout=("causal_ntp", "prefix_lm")[j % 2],
                    memory=True,
                    retrieval=3,
                    difficulty=d,
                    delivered="transfer" if j % 4 >= 2 else "emerging",
                )
                edit = {
                    0: "symbol",
                    3: "measurement",
                    5: "relation",
                    10: "relation",
                    11: "relation",
                    12: "assignment",
                    7: "manual",
                    8: "manual",
                }.get(i, "binding")
                if i == 2 and d == 2 or i == 9 and d:
                    edit = "alias"
                a = scene(w, tok)
                b = scene(w, tok, edit=edit)
                if i in (7, 8):
                    for device in (0, 1):
                        switched = scene(w, tok, edit=f"tab{device}")
                        assert a.book == switched.book and a.events[device].answer != switched.events[device].answer
                        assert a.events[1 - device].answer == switched.events[1 - device].answer
                        collate([switched.public(w)], tok)
                        counts["tab_changes"] += 1
                event = int(i == 12)
                assert a.events[event].answer != b.events[event].answer
                if a.events[event].channel in ("mixed", "book"):
                    assert a.ids[: a.events[event].start] == b.ids[: b.events[event].start]
                if i == 12:

                    def values(t):
                        lines = t.splitlines()
                        j = next(j for j, line in enumerate(lines) if line.startswith(("Trial |", "Under ")))
                        return [
                            re.search(r"([2-7]) steps", line)[1]
                            for line in lines[j - a.structure["demonstrations"] : j]
                        ]

                    assert values(a.text) == values(b.text)
                    if not a.structure["repeat_operator"]:
                        assert a.events[0].answer == b.events[0].answer
                for obj in (a, b):
                    trace = []
                    collate([obj.public(w)], tok, audit=trace)
                    assert all(x["scored"] for x in trace[0])
                counts[w["layout"]] += 1
                counts[edit] += 1
            result[f"{skill}/{d}"] = counts
            print(skill, d, counts, flush=True)
    return result


def audit(root):
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    corpus = PackedCorpus(root, tok)
    counts = Counter()
    retired = Counter()
    for shard in range(6):
        for row in lines(root / f"worlds/{shard}.jsonl"):
            w = row["window"]
            if row["split"] == "train" and w["skill"] in (1, 2, 9) and w["memory"] and channel(w) == "book":
                a = scene(w, tok)
                if a.structure["revision"]:
                    (old,) = [r for r in a.book.records if r.key == "tag" and r.version == 1]
                    name = old.text.split(": ")[1].rstrip(".")
                    assert f"old tag read {name}." in tok.decode(list(a.ids[: a.events[0].start]))
                    assert tok.encode(name) != list(a.events[0].answer)
                    retired[name] += 1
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
                    assert len(set(demos[-4:])) == 4 and len(rules) == 4
                    guess = next(v for v in demos[-2:] if v != given)
                    assert given == rules[first] and answer == rules[second]
                    counts["equality_correct"] += int((given if first == second else guess) == answer)
                    counts["first_recency"] += int(given == demos[-1])
                    counts["second_recency"] += int(answer == demos[-1])
                    counts["distinct"] += int(first != second)
                    if first != second:
                        counts["distinct_correct"] += int(guess == answer)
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
    for key in ("shortcut", "equality_correct", "first_recency", "second_recency"):
        assert counts[key] / counts["two"] <= 0.55
    assert counts["distinct_correct"] / counts["distinct"] <= 0.40
    print(counts, flush=True)
    s = initial()
    history = []
    from dev_slm.data.scorecard import local_binding

    local = Counter()
    aliases = Counter()
    for u in range(1, 3053):
        plan = advance_plan(s, "pass")
        if u in REVIEWS and 12 in selected(u):
            k = s["skills"][12]
            history.append([u, k["difficulty"], k["reason"]])
        for w in plan["windows"]:
            if w["skill"] in (1, 2, 9) and not w["memory"]:
                local_binding(scene(w, tok).text, w["skill"], local)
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
    assert min(local["competing"], local["local_alias"]) >= 64
    for k in ("competing", "local_alias"):
        assert local[k + "_first"] / local[k] < 0.65
    assert min(aliases["prefix_lm"], aliases["causal_ntp"]) >= 64
    print(aliases, history, flush=True)
    assert len(retired) >= 8 and sum(retired.values()) >= 64
    perfect = levels()
    singles = 0
    for u in REVIEWS:
        for i in selected(u):
            weak = levels((i, u))
            assert all(a["difficulty"] >= b["difficulty"] for a, b in zip(perfect, weak, strict=True))
            assert all(len(a["baselines"]) >= len(b["baselines"]) for a, b in zip(perfect, weak, strict=True))
            singles += 1
    assert len(perfect[12]["baselines"]) == 3
    return dict(
        retired=dict(distinct=len(retired), events=sum(retired.values())),
        release=corpus.digest,
        lessons=lesson_checks(tok),
        conventions=counts,
        aliases=aliases,
        local=local,
        acquisition=history,
        single_misses=singles,
    )


if __name__ == "__main__":
    result = audit(Path(sys.argv[1]))
    print(result)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
