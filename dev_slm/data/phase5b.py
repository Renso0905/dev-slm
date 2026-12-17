"""Phase 5I local candidate build. No training or confirmation dispatch."""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.corpus import lines, sha
from dev_slm.data.development_stream import collate
from dev_slm.data.events import scene
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import (
    POOL,
    REVIEWS,
    SOURCES,
    Pilot,
    apply_review,
    atomic,
    initial,
    phase,
    plan_update,
    seed,
    ticket,
)

PARENT = "27875d145cc1ac72949bc9306d6f2627246a95ab19e2acb9b8003df493468986"


def reuse(old, out, inventory, pin):
    from dev_slm.data.forward_replay import build_replay

    if not pin or inventory is None or sha(inventory) != pin:
        raise ValueError("Pinned independent unit inventory required")
    manifest = old / "manifest.json"
    if sha(manifest) != PARENT:
        raise ValueError("Incorrect Phase 5G parent")
    original = json.loads(manifest.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    for rel, expected in original["files"].items():
        if not rel.startswith(("sources/", "index/")):
            continue
        f = old / rel
        if not f.resolve().is_relative_to(old.resolve()) or sha(f) != expected:
            raise ValueError(rel)
        dest = out / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f, dest)
        if sha(dest) != expected:
            raise ValueError(rel)
    for folder in ("worlds", "books", "audit"):
        (out / folder).mkdir()
    write_schedule(out, old)
    build_replay(old, out, DevelopmentalTokenizer.load(out / "index/tokenizer.json"), inventory, pin)


def write_schedule(out, old):
    ext = {w["id"] for w in lines(out / "index/windows.jsonl")}
    s = initial()
    conversation = 0
    prior = lines(old / "schedule.jsonl")
    with (out / "schedule.jsonl").open("x") as f:
        for u in range(1, 3053):
            plan = plan_update(s)
            for w in plan["windows"]:
                w["prefix"] = w["layout"] == "prefix_lm"
                ref = next(prior)
                if any(w[k] != ref[k] for k in ("id", "layout", "memory", "source", "world", "retrieval", "cursor")):
                    raise ValueError("Slot drift")
                if w["source"] == "dialogue" and w["id"] not in ext:
                    w["conversation"] = conversation
                    conversation += 1
                f.write(json.dumps(w) + "\n")
            if u in REVIEWS:
                apply_review(s, dict(**ticket(s, "base"), results={}, retention={}), "base")
    if conversation != 2931 or any(s["deficits"]):
        raise ValueError("Quota drift")
    atomic(
        out / "audit/controller.json",
        {k: s[k] for k in ("used", "memory", "buckets", "redistributed", "delivered", "fallbacks")},
    )


def rows(out, chunk):
    for w in lines(out / "schedule.jsonl"):
        if w["id"] % 6 == chunk and (w["skill"] is not None or "conversation" in w):
            yield False, w
    for k, n in {**{k: n for k, n in Pilot().sources.items() if POOL[SOURCES.index(k)]}, "dialogue": 2931}.items():
        for j in range((n + 48) // 49):
            pool = POOL[SOURCES.index(k)]
            w = dict(
                id=100000 + SOURCES.index(k) * 1000 + j,
                source=k,
                skill=pool[j % len(pool)] if pool else None,
                practice=None,
                difficulty=0,
                layout="causal_ntp",
                memory=True,
                cursor=j,
                retrieval=seed("reserved", j),
                bucket="reserved",
            )
            if w["id"] % 6 == chunk:
                yield True, w


def twins(w, a, tok, packed):
    ev = a.events[0]
    if ev.channel not in ("mixed", "book"):
        return {}

    def compare(edit, j, change):
        b = scene(w, tok, edit=edit)
        x, y = a.events[j], b.events[j]
        if x.start != y.start or a.ids[: x.start] != b.ids[: y.start] or (x.answer != y.answer) != change:
            raise ValueError("Broken matched history")
        if a.book.records == b.book.records:
            raise ValueError("Unchanged book")
        changed = {r.uid for r in b.book.records if r not in a.book.records}
        if edit in ("remap", "binding") and not changed.intersection(x.support):
            raise ValueError("Wrong intervention")
        if edit == "irrelevant" and changed.intersection(x.support):
            raise ValueError("Relevant decoy")
        return b

    twin = compare("binding", 0, True)
    compare("irrelevant", 0, False)
    divergence = next(i for i, (x, y) in enumerate(zip(a.ids, twin.ids)) if x != y)
    if not ev.start <= divergence < ev.start + len(ev.answer):
        raise ValueError("No discriminating position")
    from dataclasses import replace

    from dev_slm.data.decision import inspect_event

    def check_difference(pack, observation, event):
        delta = divergence - event.start
        point = replace(event, start=divergence, answer=event.answer[delta:], kind="difference")
        result = inspect_event(pack, observation, tok, point)
        if not result["scored"] or not result["sufficient"]:
            raise ValueError("Late evidence at first difference")
        return result

    r = check_difference(packed, a.public(w), ev)
    other = twin.public(w)
    right = collate([other], tok)
    t = check_difference(right, other, twin.events[0])
    if r["cutoff"] != t["cutoff"] or not np.array_equal(
        packed.batch.input_ids[:, : r["position"] + 1], right.batch.input_ids[:, : t["position"] + 1]
    ):
        raise ValueError("Different query or history")
    c = dict(matched=1, common_start=int(divergence > ev.start), discriminating_supported=1)
    c[f"first_difference_chunk_{r['chunk']}"] = 1
    if ev.kind == "action":
        depth = a.structure["links"]
        for i in (0, 1):
            switched = scene(w, tok, edit=f"tab{i}")
            if (
                switched.book != a.book
                or switched.events[i].answer == a.events[i].answer
                or switched.events[1 - i].answer != a.events[1 - i].answer
            ):
                raise ValueError("Unnecessary tab or coupled stations")
            c["tab_edits"] = c.get("tab_edits", 0) + 1
            if len(a.events[i].support) != depth:
                raise ValueError("Unsubstantiated chain length")
            for level, name in ((2, "manual"), (3, "bridge")):
                if depth < level:
                    continue
                changed = compare(name + ("2" if i else ""), i, True)
                if sum(x != y for x, y in zip(a.book.records, changed.book.records, strict=True)) != 1:
                    raise ValueError("Extra intervention")
                if a.events[1 - i].answer != changed.events[1 - i].answer:
                    raise ValueError("Coupled devices")
                c[name + "_edits"] = c.get(name + "_edits", 0) + 1
        c[f"links_{depth}"] = 1
        alt = compare("remap", 1, True)
        second = a.events[1]
        prediction = second.answer != ev.answer
        alternate = alt.events[1].answer != ev.answer
        if prediction == alternate:
            raise ValueError("Unbalanced binary challenge")
        check = alt.public(w)
        collate([check], tok)
        c.update(
            remaps=1,
            challenge_correct=int(prediction) + int(alternate),
            challenge_total=2,
            challenge_complete=int(prediction and alternate),
            previous_rule_correct=int(second.answer != ev.answer),
            later=1,
            repeats=int(len(a.events) == 3),
            remap_flips=int(alt.events[1].answer != second.answer),
        )
    return c


def worker(out, chunk):
    torch.set_num_threads(1)
    tok = DevelopmentalTokenizer.load(out / "index/tokenizer.json")
    totals = Counter()
    slices = defaultdict(Counter)
    failures = []
    with (
        (out / f"worlds/{chunk}.bin").open("xb") as binary,
        (out / f"worlds/{chunk}.jsonl").open("x") as docs,
        (out / f"books/{chunk}.jsonl").open("x") as library,
    ):
        for val, w in rows(out, chunk):
            k = w["id"]
            totals["scheduled"] += 1
            try:
                a = scene(w, tok, validation=val)
                ids = a.ids
                if tuple(tok.encode(a.text)) != ids or any((v < 16 and v != 11) or v >= 8192 for v in ids):
                    raise ValueError("token drift")
                split = "validation" if val else "train"
                if not val:
                    row = a.public(w)
                    audit = []
                    packed = collate([row], tok, audit=audit)
                    trace = audit[0]
                    x = trace[0]
                    stats = Counter(
                        windows=1,
                        events=len(trace),
                        enabled=int(w["memory"]),
                        book=int(w["memory"] and bool(a.book.records)),
                        scored=int(x["scored"]),
                        attempted=int(x["attempted"]),
                        nonempty=int(x["nonempty"]),
                        sufficient=int(x["sufficient"]),
                        dependent=int(x["channel"] in ("mixed", "book")),
                        revision=int(a.structure["revision"] and any(r.version > 1 for r in a.book.records)),
                        missing=int(x["kind"] == "missing"),
                    )
                    stats.update(twins(w, a, tok, packed))
                    stats["label_redraws"] += a.structure["label_redraws"]
                    if x["kind"] == "route" and w["skill"] == 6:
                        stats["route_" + str(a.structure["links"])] += 1
                    if x["kind"] == "rule" and a.structure["links"] == 4:
                        stats["two_operators"] += 1
                        twin = scene(w, tok, edit="operator")
                        if a.events[1].answer == twin.events[1].answer or a.events[0].answer != twin.events[0].answer:
                            raise ValueError("Second symbol has no effect")
                        for j, edit in enumerate(("first_assignment", "assignment")):
                            changed = scene(w, tok, edit=edit)
                            if changed.events[j].answer == a.events[j].answer:
                                raise ValueError("Unused assignment")
                            if (
                                not a.structure["repeat_operator"]
                                and changed.events[1 - j].answer != a.events[1 - j].answer
                            ):
                                raise ValueError("Coupled assignments")
                            stats[edit] += 1
                        stats["operator_edits"] += 1
                        stats["same_operator"] += int(a.structure["repeat_operator"])
                    if x["kind"] in ("name", "action"):
                        stats[f"{x['kind']}_form_{a.structure['style']}"] += 1
                    if w["preview"]:
                        stats["guided_" + w["preview"]] += 1
                    stats["dependent_events"] += packed.stats.get("dependent", 0)
                    stats["supported_events"] += packed.stats.get("supported", 0)
                    stats["cue_in_query"] += int(x["cue"] and x["attempted"])
                    stats["cue_at_required"] += int(x["cue"] and x["sufficient"])
                    if w["skill"] in (7, 8) and w["memory"]:
                        stats["allocated_actions"] += 1
                    if w["skill"] == 2 and w["memory"]:
                        stats["allocated_names"] += 1
                    if x["kind"] == "action":
                        first, second = a.events[:2]
                        stats["all_remaps"] += 1
                        stats["all_later"] += len(a.events) - 1
                        stats["all_prior_correct"] += int(second.answer != first.answer) * (len(a.events) - 1)
                        stats["all_repeats"] += len(a.events) - 2
                        stats["last_correct"] += int(second.answer == first.answer) + len(a.events) - 2
                        stats["switch_wrong_flip"] += a.text.count("goal changed")
                        stats["red"] += int(tok.decode(list(second.answer)) == "red")
                        stats["actions"] += 1
                        stats["switch"] += int("goal changed" in a.text) * 2
                        if w["memory"]:
                            stats["memory_actions"] += 1
                            stats["timely"] += int(x["scored"] and x["sufficient"])
                    if x["kind"] == "name" and w["memory"]:
                        stats["names"] += 1
                        if x["channel"] == "book":
                            stats.update(
                                required_names=1,
                                prior=int(x["prior"]),
                                copied=int(x["copy"]),
                                multi=int(x["length"] > 1),
                            )
                            stats[f"length_{x['length']}"] += 1
                    if w["skill"] == 6 and a.structure["links"] >= 2:
                        stats["composition"] += 1
                    for j, ok in enumerate(x["mtp"]):
                        stats[f"mtp{j + 2}_supported"] += int(ok)
                    totals.update(stats)
                    part = phase((k - 1) // 32 + 1) + 1
                    for axis in (
                        f"{part}/{w['layout']}",
                        f"{part}/{w['layout']}/{w['source']}",
                        f"skill/{w['skill']}/{w['difficulty']}/{x['channel']}/{int(w['memory'])}",
                        f"domain/{a.structure['domain']}",
                    ):
                        slices[axis].update(stats)
                else:
                    totals["validation"] += 1
                b = a.book
                d = dict(
                    window=w,
                    split=split,
                    family=b.scope.world,
                    n=len(ids),
                    offset=binary.tell() // 2,
                    text=a.text,
                    sha256=hashlib.sha256(a.text.encode()).hexdigest(),
                    fingerprint=a.fingerprint(w),
                )
                docs.write(json.dumps(d) + "\n")
                binary.write(np.asarray(ids, dtype="<u2").tobytes())
                library.write(json.dumps(dict(id=k, split=split, **asdict(b))) + "\n")
            except Exception as err:
                failures.append([k, str(err)])
                if len(failures) <= 3:
                    print(chunk, k, str(err), flush=True)
                if len(failures) > 24:
                    raise
            if totals["scheduled"] % 2000 == 0:
                print(chunk, totals["scheduled"], len(failures), flush=True)
    atomic(out / f"audit/part{chunk}.json", dict(totals=totals, slices=slices, failed=failures))
    return len(failures)


def build(old, out, *, inventory, pin):
    reuse(old, out, inventory, pin)
    with ProcessPoolExecutor(6) as pool:
        errors = sum(pool.map(worker, [out] * 6, range(6)))
    totals = Counter()
    slices = defaultdict(Counter)
    for n in range(6):
        x = json.loads((out / f"audit/part{n}.json").read_bytes())
        totals.update(x["totals"])
        for k, v in x["slices"].items():
            slices[k].update(v)
    atomic(out / "audit/events.json", dict(totals=totals, slices=slices, rejected=errors, retried=0))
    print(totals)
    if errors or totals["windows"] != 64459:
        raise ValueError("Rejected observations, do not freeze")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("old", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    args = parser.parse_args()
    build(args.old, args.out, inventory=args.inventory, pin=args.inventory_sha256)
