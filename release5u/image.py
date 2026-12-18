"""Build a deterministic, detached 10-source image. The compiler cannot issue a release."""

import argparse
import json
from array import array
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from curriculum5q.allocation import Allocation, check
from curriculum5q.delivery import Curriculum
from dev_slm.data.development_sources import sha
from dev_slm.data.development_stream import Observation
from dev_slm.data.events import scene
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope
from dev_slm.train.development import digest
from readiness5t.contract import binding, isolated, read
from readiness5t.report import REPORT
from tools.experience5l.catalog import inputs

PARENT = "91ca79377c3ded868bb30676ee471a810d3007ec92433c0da924d33b5b03fbc4"
FILES = {"slots", "worlds", "natural", "ordinary", "retained", "groups", "catalog"}


def parent():
    check(sha(REPORT) == PARENT, "Wrong 5T evidence")
    c = binding()
    check(c == read(REPORT)["contract"], "Parent drift")
    return c


def build(index, workshop, tokenizer, out):
    isolated()
    c = parent()
    source = Curriculum(index, workshop, tokenizer)
    base = source.base
    a = source.allocation
    check(
        base.review_only
        and not base.approval
        and base.digest == c["corpus"]
        and a.fingerprint == c["allocation"]
        and base.monitor == c["monitor"],
        "Wrong image source",
    )
    out.mkdir(exist_ok=False, parents=True)
    files = {}

    def put(name, rows):
        path = out / (name + ".jsonl")
        with path.open("xb") as f:
            for key, value in rows:
                f.write(
                    (json.dumps([key, value], sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
                )
        files[name] = sha(path)

    def observations():
        for n, keys in sorted(base.parts.items()):
            segments = []
            for key in keys:
                offset, size, split, _ = base.docs[key]
                check(split == "train", "Reserved document")
                segments.append(base.ids[offset : offset + size].tolist())
            yield n, segments

    put("slots", sorted(a.slots.items()))
    put("worlds", sorted(base.worlds.items()))
    put("natural", observations())
    put("ordinary", ((m.document, ids) for m, ids, _ in base.validation))
    put("retained", sorted(a.retained.items()))
    put(
        "groups",
        (
            (i, dict(ids=g["ids"], n=g["n"], family=g["family"], split=g["split"], chain=g["chain"]))
            for i, g in enumerate(a.groups)
            if g["split"] == "train"
        ),
    )
    put("catalog", sorted(a.catalog.items()))
    m = dict(
        schema="unified-10-image.1",
        parent=PARENT,
        contract=digest(c),
        files=files,
        windows=c["windows"],
        allocation=c["allocation"],
        monitor=c["monitor"],
        tokenizer=c["tokenizer"],
        plan=c["evaluation_plan"],
    )
    (out / "image.json").write_bytes((json.dumps(m, sort_keys=True, indent=2) + "\n").encode())
    print("Image", sha(out / "image.json"))


def inspect(root, pin):
    path = root / "image.json"
    check(not path.is_symlink() and sha(path) == pin, "Untrusted image")
    m = read(path)
    c = parent()
    check(
        m["schema"] == "unified-10-image.1"
        and m["parent"] == PARENT
        and m["contract"] == digest(c)
        and m["windows"] == c["windows"]
        and m["allocation"] == c["allocation"]
        and m["monitor"] == c["monitor"]
        and m["tokenizer"] == c["tokenizer"]
        and m["plan"] == c["evaluation_plan"]
        and set(m["files"]) == FILES
        and {p.name for p in root.iterdir()} == {"image.json", *(k + ".jsonl" for k in FILES)},
        "Invalid image scope",
    )
    for name, pin in m["files"].items():
        p = root / (name + ".jsonl")
        check(not p.is_symlink() and p.resolve().parent == root.resolve() and sha(p) == pin, "Image file drift")
    return m


def table(root, name):
    result = {}
    with (root / (name + ".jsonl")).open("rb") as f:
        for line in f:
            key, value = json.loads(line)
            check(key not in result, "Duplicate image address")
            result[key] = [array("H", seq) for seq in value] if name == "natural" else value
    return result


class Router(Allocation):
    def __init__(self, root, m):
        self.fingerprint = m["allocation"]
        self.slots = table(root, "slots")
        self.catalog = table(root, "catalog")
        self.groups = table(root, "groups")
        self.retained = table(root, "retained")
        self.pools = defaultdict(list)
        for k, r in self.catalog.items():
            check(r["split"] == "train" and r["family"] == k, "Reserved workshop")
            self.pools[r["skill"], r["level"], bool(r["book_ids"])].append((r["token_count"], k))
        for pool in self.pools.values():
            pool.sort(reverse=True)
        check(
            len(self.catalog) == 20000
            and len(self.groups) == 234
            and len(self.retained) == 977
            and all(g["split"] == "train" and len(g["ids"]) == g["n"] for g in self.groups.values())
            and {i for slot in self.retained.values() for i in slot["records"]} == set(self.groups),
            "Supply mismatch",
        )


class Image:
    def __init__(self, root, tokenizer, pin):
        m = inspect(root, pin)
        self.pin = pin
        self.tok = inputs(tokenizer)
        self.monitor = m["monitor"]
        self.allocation = Router(root, m)
        self.natural = table(root, "natural")
        self.worlds = table(root, "worlds")
        self.validation = [
            (SimpleNamespace(document=k, split="validation", replay=False), tuple(ids), set())
            for k, ids in table(root, "ordinary").items()
        ]
        slots = self.allocation.slots
        replay = {n for n, w in slots.items() if w["source"] == "replay"}
        check(
            len(self.validation) == self.monitor["documents"]
            and len(replay) == 1953
            and set(self.natural) | set(self.worlds) | replay == set(slots) == set(range(1, 97665))
            and len(self.natural) + len(self.worlds) + len(replay) == len(slots)
            and inspect(root, pin) == m,
            "Image coverage",
        )
        self.base = self

    def observe(self, w, tok):
        n = w["id"]
        slot = self.allocation.slots[n]
        check(tok is self.tok and w["source"] != "replay", "Bad observation request")
        if n in self.natural:
            parts = self.natural[n]
            return Observation(
                Book(Scope(f"local-{n}", "train"), ()),
                tuple(parts[0]),
                w["source"],
                w["layout"],
                w["memory"],
                segments=tuple(map(tuple, parts[1:])),
            )
        req = dict(w, prefix=w["layout"] == "prefix_lm")
        if "conversation" in slot:
            req["conversation"] = slot["conversation"]
        check(set(req) == set(slot), "Unknown scene fields")
        result = scene(req, tok)
        check(req != slot or result.fingerprint(req) == self.worlds[n], "Scene drift")
        return result.public(req)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("index", "workshop", "tokenizer", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
