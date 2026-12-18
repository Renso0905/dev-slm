"""Compare both directions with ordinary candidate partitions. No benchmark or confirmation access."""

import argparse
import json
from collections import Counter
from itertools import chain
from pathlib import Path

from dev_slm.data.development_sources import normalize, sha
from dev_slm.data.overlap import documents
from tools.check5l import verify_files
from tools.experience5l.catalog import Overlap, inputs, line

PARENT = "8755b6fe285c77917a301de6cae01bf32c7064b7542263f1dad43ed69da4eec5"


def compare(reserved, training):
    scan = Overlap()
    totals = Counter()
    for k, text, ids in reserved:
        scan.add(text, list(map(int, ids)), "validation")
        totals["reserved_" + k] += 1
    # Only compare across the boundary. Repeated source cards can occur in related books.
    seen = set()
    for k, text, ids in training:
        if k == "book":
            if text in seen:
                continue
            seen.add(text)
        scan.add(text, list(map(int, ids)), "train")
        totals["train_" + k] += 1
    return totals


def new(root, tok, split):
    with (root / f"{split}.jsonl").open(encoding="utf8") as data:
        for row in data:
            text = json.loads(row)["text"]
            yield "lesson", text, tok.encode(text)
    if split == "train":
        seen = set()
        with (root / "books.jsonl").open(encoding="utf8") as data:
            for row in data:
                for r in json.loads(row)["records"]:
                    text = r["text"]
                    key = normalize(text)
                    if key not in seen:
                        seen.add(key)
                        yield "book", text, tok.encode(text)


def check(args):
    tok = inputs(args.tokenizer)
    verify_files(args.root, args.manifest)
    parent = args.parent
    if sha(parent / "manifest.json") != PARENT:
        raise ValueError("Unexpected parent")
    m = json.loads((parent / "manifest.json").read_bytes())
    for path, pin in m["files"].items():
        if path.startswith(("index/", "books/", "worlds/", "replay/")) and sha(parent / path) != pin:
            raise ValueError("Changed comparison source")
    earlier = compare(chain(documents(parent, True), new(args.root, tok, "validation")), new(args.root, tok, "train"))
    print(earlier, flush=True)
    # Existing training books may recur within 5J. Only compare against the new reservations.
    later = compare(new(args.root, tok, "validation"), documents(parent, False))
    print(later, flush=True)
    return dict(manifest=args.manifest, prior=PARENT, vs_current_and_prior=earlier, vs_new=later, cross_flags=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("tokenizer", "root", "parent", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--manifest", required=True)
    args = p.parse_args()
    result = check(args)
    with args.out.open("xb") as out:
        out.write(line(result))
