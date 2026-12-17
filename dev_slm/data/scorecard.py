"""Reconcile workshop-1 exposures with workshop-2, with no evaluation or training dispatch."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dev_slm.data.corpus import lines, sha
from dev_slm.data.events import prediction
from dev_slm.data.phase5b import PARENT
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import atomic, phase


def key(w):
    return f"{phase((w['id'] - 1) // 32 + 1) + 1}/{w['layout']}"


def before(root):
    if sha(root / "manifest.json") != PARENT:
        raise ValueError("Wrong parent")
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    pattern = re.compile(r"tried tag (\w+) to make the \w+ (\w+)\. The indicator (lit up|stayed dark)")
    cells = defaultdict(Counter)
    for n in range(6):
        for doc in lines(root / f"worlds/{n}.jsonl"):
            if doc["split"] != "train":
                continue
            w = doc["window"]
            t = doc["text"]
            c = cells[key(w)]
            if w["memory"] and w["skill"] == 2 and "I called the" in t:
                name = t.split("I called the")[1].split('"')[1].strip("!")
                c["names"] += 1
                c["prior"] += int("I looked for " + name + " among" in t.split("I called the")[0])
            if w["skill"] not in (7, 8) or "The indicator" not in t:
                continue
            a = pattern.findall(t)
            tag, goal, outcome = a[0]
            c["all_later"] += len(a) - 1
            c["all_prior_correct"] += sum(((x == tag) == (y == goal)) == (z == outcome) for x, y, z in a[1:])
            if not w["memory"]:
                continue
            raw = len(tok.encode(t.split("The indicator ", 1)[0] + "The indicator"))
            c["memory_actions"] += 1
            c["timely"] += int(raw >= 96 if w["prefix"] else prediction(raw) >= 128)
    count = sum(cells.values(), Counter())
    if count["timely"] != 644 or count["all_prior_correct"] != 90533:
        raise ValueError("Wrong diagnostic coverage")
    return cells


def heuristics(root):
    # Each challenge has one prior outcome and a completely new tag. The controlled
    # repeat is scored separately. No access to the expected outcome when guessing.
    pattern = re.compile(
        r"At the (\w+) \w+, \w+ tried the (\w+) tag hoping for (\w+)\. The indicator turned (red|blue)\."
    )
    scores = Counter()
    for n in range(6):
        docs = lines(root / f"worlds/{n}.jsonl")
        books = lines(root / f"books/{n}.jsonl")
        for doc, book in zip(docs, books, strict=True):
            w = doc["window"]
            if doc["split"] != "train" or w["skill"] not in (7, 8):
                continue
            text = doc["text"]
            matches = list(pattern.finditer(text))
            if not matches:
                continue
            first, second = matches
            station, tag, goal, answer = second.groups()
            prior = text[: second.start(4)]
            colors = re.findall(r"\b(red|blue)\b", prior)
            records = [r["text"] for r in book["records"] if "disconnected" not in r["text"]]
            predictions = dict(
                previous=first.group(4),
                flip="red" if first.group(4) == "blue" else "blue",
                goal=goal,
                side="red" if station in ("east", "north") else "blue",
                frequency=max(("red", "blue"), key=colors.count),
                last=colors[-1],
                order="blue",
            )
            if records:

                def candidate(r):
                    found = re.findall(r"\b(red|blue)\b", r)
                    return found[0] if found else None

                predictions["record_group"] = next((candidate(r) for r in records if candidate(r)), None)
                predictions["lexical"] = candidate(
                    max(records, key=lambda r: len(set(re.findall(r"\w+", r)) & {station, tag}))
                )
            for name, pred in predictions.items():
                scores[name + "_n"] += 1
                scores[name + "_answered"] += int(pred is not None)
                scores[name + "_correct"] += int(answer == pred)
            scores["windows"] += 1
            scores["repeats"] += int("tag again showed" in text)
    return scores


def run(old, index, out):
    events = json.loads((index / "audit/events.json").read_bytes())
    past = before(old)
    scores = heuristics(index)
    if scores["windows"] != events["totals"]["actions"] or scores["repeats"] != events["totals"]["all_repeats"]:
        raise ValueError("Unparsed outcomes")
    pairs = {k: dict(before=v, after=events["slices"][k]) for k, v in past.items()}
    groups = defaultdict(dict)
    for d in lines(index / "index/documents.jsonl"):
        bucket = groups[d["provider"]]
        if bucket.setdefault(d["family"], d["split"]) != d["split"]:
            raise ValueError("Split reuse")
    exposure = Counter(j for w in json.loads((index / "replay/schedule.json").read_bytes()) for j in w["records"])
    replay = json.loads((index / "replay/forward.json").read_bytes())
    if len(exposure) != 363 or {min(exposure.values()), max(exposure.values())} != {69, 70}:
        raise ValueError("Replay drift")
    atomic(
        out,
        dict(
            parent=PARENT,
            manifest=sha(index / "manifest.json"),
            cells=pairs,
            heuristics=scores,
            source_groups={k: Counter(d.values()) for k, d in groups.items()},
            replay=dict(
                unique=sum(replay[j]["n"] for j in exposure),
                instances=sum(exposure.values()),
                charged_content=sum(replay[j]["n"] * q for j, q in exposure.items()),
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("old", "index", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
