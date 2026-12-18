"""Audit development-only responders against public evidence. No learner or private probe keys."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases, variant
from dev_slm.eval.generalization import parse_action, trial
from dev_slm.eval.world_probes import acquisition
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
        if "code for" in q:
            pairs = re.findall(r'The (\w+) code reads "([^"]+)"', ctx)
            return pairs[0][1] if self.blind else dict(pairs)[q.split()[-2]]
        if "hold now" in q:
            values = {r[0]: r[-1] for r in facts if r[1] == "holds"}
            key = next(r[-1] for r in facts if r[1] == "means" and r[0] == q.split()[-3])
            return next(iter(values.values())) if self.blind else values[key]
        if "own now" in q:
            owners = re.findall(r"(\w+) owned (\w+)", ctx)
            return owners[0][1] if self.blind else next(v for owner, v in owners if owner != q.split()[-3])
        if "keep?" in q:
            if self.blind:
                return facts[0][-1]
            if "of these two people" in q:
                who = q.split("keep? ")[1].rstrip(".").split(" and ")[int("second" in q.split())]
            else:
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
        if "piece wins" in q or "piece loses" in q:
            if self.blind:
                return w[0 if "lighter" in ctx else 5]
            xs = sorted((int(n), name) for name, n in re.findall(r"(\w+) weighs (\d+)", ctx))
            return xs[int("heavier" in ctx) ^ int("loses" in q)][1]
        if "piece means go" in q:
            if self.blind:
                return w[0 if "exchange" in ctx else 3]
            table = {col: n for n, col in re.findall(r"(\w+) is (\w+)", ctx)}
            cue = "wait" if "exchange" in ctx else "go"
            return table[re.search(r"(\w+) means " + cue, ctx)[1]]
        if "is in bin" in q:
            if self.blind:
                return next(r[0] for r in facts if "case" in r)
            box = next(r[1] for r in facts if r[0] == "Case" and r[-1] == q.split()[-1][:-1])
            return next(r[0] for r in facts if r[-1] == box)
        if "which item" in q:
            if self.blind:
                sinks = {r[-1] for r in facts} - {r[0] for r in facts}
                return next(iter(sinks)) if len(sinks) == 1 else "unknown"
            anchor = q.split()[-1].rstrip("?")
            reverse = any(v in q for v in ("follows", "ranks below", "is right of"))
            return next(r[-1] if reverse else r[0] for r in facts if r[0 if reverse else -1] == anchor)
        if "taps at" in q:
            signal = q.split()[-1].rstrip("?")
            base = 2 if self.blind else int(next(r[4] for r in facts if "tap" in r))
            return str(base + next(1 if "above" in r else -1 for r in facts if r[0] == signal))
        if "button at" in q:
            signal = q.split("button at ")[1].split()[0]
            gate = "gate" in q
            hits = [r for r in facts if ("opens" if gate else "earns") in r]
            if not hits:
                return "unknown"
            origin = hits[0][1].strip(",")
            result = hits[0][2]
            if self.blind:
                return result
            inverted = False
            for _ in range(2):
                if signal == origin:
                    break
                rel = next((r for r in facts if r[0] == signal), None)
                if not rel:
                    return "unknown"
                inverted ^= "reversed" in rel
                signal = rel[-1]
            if signal != origin:
                return "unknown"
            return {"gold": "pink", "pink": "gold", "red": "green", "green": "red"}[result] if inverted else result
        if " tag " in q or "which tag" in q:
            owners = [r for r in facts if "for" in r and r[1:3] == ["is", "a"]]
            if self.blind:
                return owners[0][0]
            trait = next(r[2] for r in facts if r[0] == "Use" and r[-1] in re.findall(r"\w+", q))
            label = next(r[1] for r in facts if r[0] == "A" and r[-1] == trait)
            return next(r[0] for r in owners if r[3] == label)
        if "carries the key" in q:
            keys = [r[0] for r in facts if r[1] == "opens" and r[-1] == q.split()[-1].strip("?")]
            people = [r for r in facts if r[1] == "carries"]
            if self.blind:
                return people[0][0] if people else "unknown"
            return next((r[0] for r in people if r[-1] in keys), "unknown")
        if " carry" in q:
            target = q.split(" carry")[0].split()[-1]
            if "aliases carry?" in q:
                target = q.split("carry? ")[1].rstrip(".").split(" and ")[int("second" in q.split())]
            for _ in range(4):
                row = next((r for r in facts if r[0] == target), None)
                if not row:
                    break
                if row[1] == "carries":
                    return row[-1]
                # Prefer a direct binding when there is also a cycle edge.
                matches = [r for r in facts if r[0] == target and r[1] == "carries"]
                if matches:
                    return matches[0][-1]
                target = row[-1]
            return "unknown"
        if "same role as" in q:
            words = re.findall(r"\w+", q)
            if self.blind:
                return next((r[0] for r in facts if r[0] not in words), "unknown")
            site = words[1] if words[0] == "at" else words[words.index("at") + 1]

            def roles(place):
                row = next(r for r in facts if r[-1] == place)
                pair = [row[0], row[-3]]
                return pair[::-1] if "guided" in row else pair

            return roles(site)[roles(words[-1]).index(words[-3])]
        if "same lending role" in q:
            if self.blind:
                return ctx.split(".")[1].split()[-1]

            def roles_in(sentence):
                row = sentence.split()
                pair = [row[0], row[-1]]
                return pair[::-1] if "borrows" in row else pair

            return roles_in(ctx.split(".")[1])[roles_in(ctx.split(".")[0]).index(q.split()[-1].strip("?"))]
        if "can swim" in q:
            swimmers = [r[1] for r in facts if r[0] == "Every"]
            people = [r for r in facts if r[1] == "is"]
            if self.blind:
                return people[0][0]
            return next(r[0] for r in people if r[-1] in swimmers)
        if "last see" in q:
            who = q.split(" last see")[0].split()[-1]
            return next(r[6] for r in facts if "saw" in r and (self.blind or r[0] == who))
        if "look first" in q:
            observer = ctx.split("While ")[1].split()[0]
            seen = observer == q.split(" look first")[0].split()[-1]
            return ctx.split(".")[int(seen and not self.blind)].split()[-1]
        if "was the speaker" in q:
            places = re.findall(r"\bat (\w+)", ctx)
            return places[0 if self.blind or "yesterday" in q else 1]
        if "walked farther" in q:
            trips = re.findall(r"(\w+) walked (\d+) (\w+)", ctx)
            trips = list(dict.fromkeys(trips))
            if self.blind or len(trips) != 2 or len({unit for _, _, unit in trips}) != 1:
                return "unknown"
            return max(trips, key=lambda v: int(v[1]))[0]
        if "arrived earlier" in q or "outrank " in q:
            local = "arrived" in q
            edges = re.findall(r"(\w+) arrived before (\w+)", ctx) if local else [(r[0], r[-1]) for r in facts]
            first = [x for x, y in edges if any(z == y for z, t in edges)]
            if self.blind or len(first) != 1:
                return "unknown"
            return first[0] if local else ("yes" if first[0] == q.split(" outrank")[0].split()[-1] else "no")
        if "the same as" in q:
            matches = sum("matches" in r for r in facts)
            return (
                "unknown"
                if self.blind or not matches or len({r[0] for r in facts}) < 2
                else ("yes" if matches == 2 else "no")
            )
        return None


class Reduced(Control):
    """5E failure controls. Solve companion tasks normally using public information."""

    def solve(self, q, ctx, w, facts):
        if "button at" in q:
            signal = q.split("button at ")[1].split()[0]
            facts = [r for r in facts if "opens" not in r]
            if not any(r[0] == signal or (r[0] == "At" and r[1] == signal + ",") for r in facts):
                return "unknown"
            point = next(r for r in facts if "earns" in r)
            return point[7 if "gate" in q or any(r[0] == signal and "reversed" in r for r in facts) else 2]
        if "taps at" in q:
            return next("3" if "above" in r else "1" for r in facts if r[0] == q.split()[-1][:-1])
        if "last see" in q:
            return next(r[6] for r in facts if "saw" in r)
        if "look first" in q:
            return ctx.split(".")[int("watched" in ctx)].split()[-1]
        if " carry" in q and any("names" in r for r in facts):
            return next(r[-1] for r in facts if "carries" in r and any("names" in t and r[0] in t for t in facts))
        if any(word in q for word in ("walked farther", "arrived earlier", "the same as", "outrank ")):
            return "unknown"
        return super().solve(q, ctx, w, facts)


class Omission(Control):
    """5F failures using only the public read. Omit one operation at a time."""

    def __init__(self, tok, operation):
        super().__init__(tok, False)
        self.operation = operation

    def solve(self, q, ctx, w, facts):
        if self.operation == "goal_rank" and "tag" in q.split():
            trait = next(row[2] for row in facts if row[0] == "Use")
            kind = next(row[1] for row in facts if row[0] == "A" and row[-1] == trait)
            return next(row[0] for row in facts if row[1:3] == ["is", "a"] and row[3] == kind)
        if self.operation == "room_rank" and "carries the key" in q:
            key = next(row[0] for row in facts if row[1] == "opens")
            return next(row[0] for row in facts if row[1] == "carries" and row[-1] == key)
        if self.operation == "bin_rank" and "is in bin" in q:
            case = next(row[1] for row in facts if row[0] == "Case")
            return next(row[0] for row in facts if row[-1] == case)
        if self.operation == "anchor_rank" and "end tag" in q:
            down = "ranks below" in q
            endpoints = {r[-1 if down else 0] for r in facts} - {r[0 if down else -1] for r in facts}
            return next(r[-1 if down else 0] for r in facts if r[-1 if down else 0] in endpoints)
        if self.operation == "site_rank" and "same role as" in q:
            # Read the two roles, but always choose the same target site.
            source = q.split()[-1].rstrip("?")
            place = next(row[-1] for row in facts if row[-1] != source)
            q = re.sub(r"at (east|west|north) who", f"at {place} who", q)
        if self.operation == "distance" and "walked farther" in q:
            if "Reports" in ctx or not re.search(r"\d", ctx):
                return "unknown"
            return w[0] if "steps" in ctx else w[4]
        if self.operation == "direct_rank" and "keep?" in q:
            return facts[0][-1]
        if self.operation == "alias_rank" and "hold now" in q:
            return next(r[-1] for r in facts if "holds" in r)
        if self.operation == "count" and "button at" in q:
            cue = q.split("button at ")[1].split()[0]
            reward = next(r[2] for r in facts if ("opens" if "gate" in q else "earns") in r)
            if not any(r[0] == cue or (r[0] == "At" and r[1].rstrip(",") == cue) for r in facts):
                return "unknown"
            if any(r[0] == cue and "reversed" in r for r in facts) and sum("reversed" in r for r in facts) == 1:
                return {"gold": "pink", "pink": "gold", "green": "red", "red": "green"}[reward]
            return reward
        return super().solve(q, ctx, w, facts)


class PublicReader:
    """All baselines see the same bounded read. Never receive the expected value."""

    def __init__(self, tok, targeted):
        self.targeted = targeted
        self.reduced = Reduced(tok, False)
        self.tokenizer = tok
        self.full = Control(tok, False)
        self.omissions = {}
        self.short = Control(tok, True)

    def respond(self, prompt, manager, read):
        self.view = (prompt, tuple(h.record.text for h in read.hits))
        self.packed = ()
        if read.hits:
            batch = manager.pack(read)
            mask = batch.chunk_tok_valid
            ids = batch.unique_ep_ids.flatten()[batch.chunk_tok_flat_idx][mask].tolist()
            origins = batch.origins[mask].tolist()
            assert ids == [v for h in read.hits for v in h.ids]
            assert origins == [
                [0, h.row, h.record.offset + j, h.record.version] for h in read.hits for j in range(len(h.ids))
            ]
            self.packed = (tuple(ids), tuple(map(tuple, origins)), tuple(h.origins for h in read.hits))
        words = re.findall(r"[a-z]+|[0-9]+", (" ".join(self.view[1]) or prompt.split("Give one answer.")[0]).lower())
        self.guesses = dict(
            shortcut=self.short.respond(prompt, manager, read)[0],
            first=words[0] if words else "unknown",
            last=words[-1] if words else "unknown",
            frequent=Counter(words).most_common(1)[0][0] if words else "unknown",
            abstain="unknown",
        )
        if self.targeted:
            self.guesses["reduced"] = self.reduced.respond(prompt, manager, read)[0]
        for name, control in self.omissions.items():
            self.guesses[name] = control.respond(prompt, manager, read)[0]
        return self.full.respond(prompt, manager, read)


def cell(tok, n, i, d, *, address=None):
    address = seed("new", i, d) if address is None else address
    g = WorldGenerator(address, "development")
    targeted = i in (6, 7, 11) or (i == 9 and d > 0) or (i == 3 and d == 2)
    reader = PublicReader(tok, targeted)
    counts = Counter()
    models = ("evidence", "shortcut", "first", "last", "frequent", "abstain")
    if targeted:
        models += ("reduced",)
    omitted = {2: ("direct_rank", "alias_rank")[:d], 3: ("distance",) if d == 2 else (), 7: ("count",)}.get(i, ())
    omitted += {6: ("anchor_rank",), 8: ("goal_rank",), 9: ("room_rank",), 10: ("site_rank",), 11: ("bin_rank",)}.get(
        i, ()
    )
    reader.omissions = {name: Omission(tok, name) for name in omitted}
    models += omitted
    pair = {name: {style: [0, n] for style in ("names", "wording")} for name in models}
    for j in range(n):
        probes = list(cases(g, (j + address) % 4, j, i, d, tok))
        assert probes
        for alt, style in enumerate(("names", "wording")):
            complete = set(models)
            views = set()
            rankings = {}
            answerability = {}
            fixed = {}
            without_query = {}
            without_evidence = {}
            for raw in probes:
                p = variant(raw, alt, d)
                answerability.setdefault(p.request.query, set()).add(p.expected)
                length = len(tok.encode(p.request.prompt)) + len(tok.reg_ids) + 16
                counts["max_length"] = max(counts["max_length"], length)
                assert length <= 1024
                row, _ = trial(reader, p, calls=4, rank=False)
                without_query.setdefault((p.request.context, reader.packed), set()).add(p.expected)
                without_evidence.setdefault(p.request.query, set()).add(p.expected)
                if p.family in ("goal_use", "bridge", "containment"):
                    assert p.condition == "supplied" and row["search_calls"] == 0
                    assert len(reader.packed[2]) == len(p.request.book.records)
                    key = (p.family, p.variant.rsplit("_", 1)[0])
                    fixed.setdefault(key, []).append((reader.packed, p))
                assert reader.view not in views, (i, d, j, p.family, "duplicate")
                views.add(reader.view)
                if p.family.startswith("binding_") or p.family == "alias_cycle" or p.variant.startswith("alias"):
                    swap = p.variant.split("_")[0]
                    ranking = reader.view[1]
                    assert ranking == rankings.setdefault(swap, ranking)
                counts["trials"] += 1
                if p.supports:
                    counts["book"] += 1
                    assert row["support_at_decision"], (i, d, j, p.family, "support")
                if not row["correct"]:
                    raise ValueError((i, d, j, style, p.family, p.variant, "reference failure"))
                for name, guess in reader.guesses.items():
                    if parse_action(guess, p.options) != p.expected:
                        complete.discard(name)
                    else:
                        counts[name + "_correct"] += 1
            for (kind, _), ((ev, a), (other, b)) in fixed.items():
                assert ev == other and a.request.context == b.request.context and a.expected != b.expected
                assert a.request.query != b.request.query and a.supports[0].isdisjoint(b.supports[0])
                assert a.supports[0] | b.supports[0] == {r.uid for r in a.request.book.records}
                counts[kind + "_packed_pairs"] += 1
            assert len(fixed) == (4 if i in (8, 9, 11) else 0)
            assert any(len(v) > 1 for v in without_query.values()), (i, d, j, "unchanged answers")
            counts["query_required"] += 1
            if i == 12:
                # Test identifiability separately at the prescribed dose. Do not count twins as fresh families.
                for twin in acquisition(g, (j + address) % 4, j, change_unseen=True):
                    if int(twin.variant) == (8, 4, 2)[d]:
                        p = variant(twin, alt, d)
                        assert trial(Control(tok, False), p, calls=4, rank=False)[0]["correct"]
                        without_evidence[p.request.query].add(p.expected)
                        counts["dose_twins"] += 1
            assert any(len(v) > 1 for v in without_evidence.values()), (i, d, j, "question-only")
            counts["evidence_required"] += 1
            for values in answerability.values():
                if "unknown" in values:
                    assert len(values) > 1, (i, d, "unmatched unknown")
                    counts["ambiguity_pairs"] += 1
            for name in complete:
                pair[name][style][0] += 1
    for name, r in pair.items():
        r["coverage"] = counts if name == "evidence" else dict(requests=counts["trials"])
        for key in ("names", "wording"):
            if name == "evidence":
                assert r[key] == [n, n]
            elif n >= 64:
                assert r[key][0] < 0.70 * n, (i, d, name, key, r[key])
    for reader_type in (reader.short, reader.full, *reader.omissions.values()):
        assert reader_type.coverage == Counter(requests=counts["trials"])
    if targeted:
        assert reader.reduced.coverage == Counter(requests=counts["trials"])
    return pair


def run(tok, n):
    result = {}
    for i, name in enumerate(SKILLS):
        for d in range(3):
            pair = cell(tok, n, i, d)
            print(i, d, pair["evidence"]["coverage"]["trials"], pair["shortcut"]["names"], flush=True)
            result[f"{name}/{d}"] = pair
    return result


if __name__ == "__main__":
    data = run(DevelopmentalTokenizer.load(Path(sys.argv[1]) / "index/tokenizer.json"), 64)
    from dev_slm.data.corpus import sha

    result = dict(release=sha(Path(sys.argv[1]) / "manifest.json"), controls=data)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
