"""Reconcile workshop-7 exposures with workshop-8, with no evaluation or training dispatch."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dev_slm.data.corpus import lines, sha
from dev_slm.data.events import channel, scene
from dev_slm.data.phase5b import PARENT
from dev_slm.data.variations import SINGLE
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import atomic


def before(root):
    if sha(root / "manifest.json") != PARENT:
        raise ValueError("Wrong parent")
    manifest = json.loads((root / "manifest.json").read_bytes())
    path = root / "audit/events.json"
    if sha(path) != manifest["files"]["audit/events.json"]:
        raise ValueError("Stale parent results")
    slices = json.loads(path.read_bytes())["slices"]
    return {k: v for k, v in slices.items() if re.fullmatch(r"[1-5]/(causal_ntp|prefix_lm)", k)}


def physical_response(records, station, tag):
    """Independent forward reading of a published installation. No private simulator state."""
    current = {r.key: r for r in sorted(records, key=lambda rec: rec.version)}
    facts = [
        r.text.split(": ")[1].rstrip(".") for r in current.values() if r.text.split(":")[0].endswith(" " + station)
    ]
    lookup = {}
    for row in facts:
        for entry in row.split(", "):
            left, right = entry.replace(" gives ", " ").replace(" shows ", " ").split()
            if left in lookup:
                raise ValueError("Ambiguous current table")
            lookup[left] = right
    answer = tag
    for depth in (1, 2, 3):
        answer = lookup[answer]
        if answer in ("red", "blue"):
            return answer, depth
    raise ValueError("Unresolved reading")


def missing(w, tok, a):
    from dev_slm.data.development_stream import collate

    # The ordinary successful visit is one completion of exactly this local history.
    full = dict(w, retrieval=1 if w["retrieval"] % 5 == 1 else 3)
    b = scene(full, tok)
    if a.ids[: a.events[0].start] != b.ids[: b.events[0].start]:
        raise ValueError("Missing status leaked into the local history")
    if tok.vocab_size == 8192:
        collate([b.public(full)], tok)
    survivors = {r for r in a.book.records if r.key != "spare"}
    if w["skill"] in (1, 2, 9):
        title = next(r.text.partition(":")[0] for r in b.book.records if r.key == "tag") + ":"
        claims = [r for r in survivors if r.text.startswith(title)]
        fixed = survivors.difference(claims)
        if not fixed.issubset(b.book.records) or any(r.key == "tag" for r in survivors):
            raise ValueError("Unmatched missing name")
        if claims:
            if tok.vocab_size == 8192:
                from dataclasses import replace

                from dev_slm.data.decision import inspect_event

                observed = a.public(w)
                event = replace(a.events[0], support=tuple(r.uid for r in claims))
                if not inspect_event(collate([observed], tok), observed, tok, event)["sufficient"]:
                    raise ValueError("Competing claims not jointly visible")
            if len({r.text for r in claims}) != 2 or not all(r.key.startswith("claim") for r in claims):
                raise ValueError("Unopposed competing claim")
        else:
            used = {r.text.split(": ")[-1].rstrip(".") for r in survivors}
            if len({tuple(tok.encode(v)) for v in SINGLE if v not in used}) < 2:
                raise ValueError("Unique remaining name")
    else:
        if not survivors.issubset(b.book.records) or set(b.events[0].support) <= {r.uid for r in survivors}:
            raise ValueError("Missing intervention failed")
        alt = scene(full, tok, edit="binding")
        if not survivors.issubset(alt.book.records) or alt.events[0].answer == b.events[0].answer:
            raise ValueError("Missing case is solvable")


def local_binding(text, skill, counts):
    """Read the ordinary local ledger before looking at its continuation."""
    import re

    lines = text.splitlines()
    pattern = r"(?:kite|lamp|drum|wagon) (\w+): ([a-z ]+)\."
    for j, row in enumerate(lines):
        pairs = re.findall(pattern, row)
        if pairs:
            break
    else:
        raise ValueError("Missing local list")
    lead, first = lines[j + 1], pairs[0][1]
    alias = re.search(r"river means (\w+)\.", row)
    # The two fields in the public list are a location and its label.
    hits = [(k, v) for k, v in pairs if lead.endswith(" " + v + ".")]
    if len(hits) != 1:
        raise ValueError("Ambiguous list completion")
    key, value = hits[0]
    prompt = lead[: -len(value) - 1]
    if alias:
        if key != alias[1] or "river" not in prompt:
            raise ValueError("Wrong local alias")
    elif not re.search(r"\b" + key + r"\b", prompt):
        raise ValueError("Wrong local binding")
    for group in ("local", f"local_{skill}", "competing" if len(pairs) > 1 else "single"):
        counts[group] += 1
        counts[group + "_first"] += int(value == first)
        counts[f"{group}_slot_{pairs.index((key, value))}"] += 1
    if alias:
        counts["local_alias"] += 1
        counts["local_alias_first"] += int(value == first)
        counts[f"local_alias_slot_{pairs.index((key, value))}"] += 1


def heuristics(root):
    scores = Counter()
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    labels = set()
    singles = set()
    ops = set()
    contexts = set()
    families = set()
    for n in range(6):
        for doc in lines(root / f"worlds/{n}.jsonl"):
            if doc["family"] in families:
                raise ValueError("Repeated world")
            families.add(doc["family"])
            w = doc["window"]
            if doc["split"] != "train" or w["skill"] is None:
                continue
            i = w["skill"]
            if i not in (1, 2, 4, 6, 7, 8, 9, 12):
                continue
            if i in (1, 2, 9) and not w["memory"]:
                local_binding(doc["text"], i, scores)
            if i in (1, 4, 9) and channel(w) != "missing":
                continue
            a = scene(w, tok)
            if doc["fingerprint"] != a.fingerprint(w):
                raise ValueError("Different realization")
            ev = a.events[0]
            contexts.add(a.structure["setting"])
            if ev.kind == "missing":
                missing(w, tok, a)
                scores["missing_checked"] += 1
                scores["conflict_checked"] += int(any(r.key.startswith("claim") for r in a.book.records))
            if ev.kind == "route" and i == 6 and ev.channel == "book":
                for j in range(1, w["links"]):
                    b = scene(w, tok, edit="sign" + str(j))
                    if b.events[0].answer == ev.answer or a.ids[: ev.start] != b.ids[: ev.start]:
                        raise ValueError("Unnecessary downstream link")
                    scores["route_interventions"] += 1
            if ev.kind == "rule" and a.structure["links"] == 4:
                ops.add(tuple(sorted(a.structure["operators"][:2])))
            if ev.kind == "name" and ev.channel == "book":
                name = tok.decode(list(ev.answer))
                labels.add(name)
                if len(ev.answer) == 1:
                    singles.add(name)
            if ev.kind != "action":
                continue
            stations, tags, goal = a.structure["attempts"]
            second = a.events[1]
            answer = tok.decode(list(second.answer))
            prior = tok.decode(list(a.ids[: second.start]))
            first = tok.decode(list(ev.answer))
            station, tag = stations[1], tags[1]
            colors = re.findall(r"\b(red|blue)\b", prior)
            records = [r.text for r in a.book.records if "disconnected" not in r.text]
            predictions = dict(
                previous=first,
                flip="red" if first == "blue" else "blue",
                goal=("red", "blue")[goal],
                side="red" if station in ("east", "north") else "blue",
                frequency=max(("red", "blue"), key=colors.count),
                last=colors[-1],
                order="blue",
            )
            if records:
                for j in (0, 1):
                    result, depth = physical_response(a.book.records, stations[j], tags[j])
                    if result != tok.decode(list(a.events[j].answer)) or depth != w["links"]:
                        raise ValueError("World disagrees with published records")
                    scores["physical_checks"] += 1
                    (entry,) = (r for r in records if stations[j] + ":" in r and " gives " in r)
                    options = [pair.split()[0] for pair in entry.split(": ")[1].split(", ")]
                    if len(set(options)) != 2 or tags[j] not in options:
                        raise ValueError("Missing competing tab")
                    outputs = [physical_response(a.book.records, stations[j], option)[0] for option in options]
                    if set(outputs) != {"red", "blue"}:
                        raise ValueError("Station alone determines reading")
                    scores[f"station_first_{j}"] += int(outputs[0] == result)
                    scores[f"station_pairs_{j}"] += 1

                def candidate(r):
                    found = re.findall(r"\b(red|blue)\b", r)
                    return found[0] if found else None

                predictions["record_group"] = next((candidate(r) for r in records if candidate(r)), None)
                predictions["lexical"] = candidate(
                    max(records, key=lambda r: len(set(re.findall(r"\w+", r)) & {station, tag}))
                )
                predictions["lexical_filled"] = predictions["lexical"] or "red"
                if depth >= 2:
                    predictions["manual_first"] = next(
                        candidate(r) for r in records if station + ":" in r and "shows" in r
                    )
                scores[f"depth_{depth}"] += 1
                scores[f"depth_{depth}_lexical"] += int(predictions["lexical"] == answer)
            for name, pred in predictions.items():
                scores[name + "_n"] += 1
                scores[name + "_answered"] += int(pred is not None)
                scores[name + "_correct"] += int(answer == pred)
            scores["windows"] += 1
            scores["repeats"] += len(a.events) - 2
        print(n, scores["windows"], flush=True)
    scores.update(
        dict(
            distinct_labels=len(labels),
            single_token_labels=len(singles),
            operator_pairs=len(ops),
            contexts=len(contexts),
            scopes=len(families),
        )
    )
    return scores


def check_refinement(s, t, c):
    n = t["memory_actions"]
    if (
        s["lexical_n"] != n
        or any(s[f"station_pairs_{j}"] != n or abs(s[f"station_first_{j}"] / n - 0.5) > 0.05 for j in (0, 1))
        or any(
            s[k] < 64
            or sum(s.get(f"{k}_slot_{j}", 0) for j in range(5)) != s[k]
            or max(s.get(f"{k}_slot_{j}", 0) for j in range(5)) > 0.65 * s[k]
            for k in ("competing", "local_alias")
        )
        or s["physical_checks"] != 2 * n
        or s["missing_checked"] != t["missing"]
        or s["lexical_correct"] / n > c["lexical_max"]
        or s["lexical_filled_correct"] / n > c["filled_lexical_max"]
        or s["distinct_labels"] < c["min_distinct_labels"]
        or s["single_token_labels"] < c["min_word_inventory"]
        or s["operator_pairs"] < c["min_operator_pairs"]
        or s["contexts"] < c["min_contexts"]
    ):
        raise ValueError("Shortcut or variety regression")
    for name in ("action", "naming"):
        prefix = "action" if name == "action" else "name"
        if sum(t.get(f"{prefix}_form_{j}", 0) > 0 for j in range(8)) < c[f"min_{name}_forms"]:
            raise ValueError("Representation collapsed")


def variety(root):
    """Comparable lexical and phrasing sample. Exclude digits, speaker punctuation and audit fields."""
    from dev_slm.train.development import seed

    vocab = set()
    phrases = set()
    ids = []
    words = 0
    for shard in range(6):
        for d in lines(root / f"worlds/{shard}.jsonl"):
            idx = d["window"]["id"]
            if d["split"] != "train" or seed("phrasing", idx) % 32:
                continue
            ids.append(idx)
            tokens = re.findall("[a-z]+", d["text"].lower())
            vocab.update(tokens)
            words += len(tokens)
            phrases.update(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return sorted(ids), dict(
        rows=len(ids), words=words, vocabulary=len(vocab), unique_fourgrams=len(phrases), fourgrams=words - 3 * len(ids)
    )


def run(old, index, out):
    events = json.loads((index / "audit/events.json").read_bytes())
    past = before(old)
    ids, before_text = variety(old)
    current, after_text = variety(index)
    if ids != current or not ids:
        raise ValueError("Invalid language sample")
    scores = heuristics(index)
    if scores["windows"] != events["totals"]["actions"] or scores["repeats"] != events["totals"]["all_repeats"]:
        raise ValueError("Unparsed outcomes")
    check_refinement(scores, events["totals"], json.loads(Path("configs/phase5c.json").read_bytes()))
    pairs = {k: dict(before=v, after=events["slices"][k]) for k, v in past.items()}
    groups = defaultdict(dict)
    for d in lines(index / "index/documents.jsonl"):
        bucket = groups[d["provider"]]
        if bucket.setdefault(d["family"], d["split"]) != d["split"]:
            raise ValueError("Split reuse")
    exposure = Counter(j for w in json.loads((index / "replay/schedule.json").read_bytes()) for j in w["records"])
    replay = json.loads((index / "replay/forward.json").read_bytes())
    from dev_slm.data.forward_replay import verify_replay
    from dev_slm.tokenizer import DevelopmentalTokenizer

    inventory = json.loads((index / "manifest.json").read_bytes())["inventory"]
    ledger = verify_replay(index, DevelopmentalTokenizer.load(index / "index/tokenizer.json"), inventory)
    if {str(i): n for i, n in exposure.items()} != ledger["exposures"]:
        raise ValueError("Replay drift")
    atomic(
        out,
        dict(
            parent=PARENT,
            language=dict(before=before_text, after=after_text),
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
