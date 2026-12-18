"""One-way, lexical overlap screen against the pinned 5L workshop. Emits counts only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from .audit import require
from .forms import panel
from .record import encode, sha

WORKSHOP = "b2011f11be5ca50a8ca86a006882850e71957b42dee8199b3c649870fa6f09bd"


def words(text):
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


def phrases(tokens, width=5):
    return {tokens[i : i + width] for i in range(len(tokens) - width + 1)}


def screen(texts, public):
    spans = set().union(*(phrases(item) for item in public))
    exact = set()
    common = set()
    count = 0
    for text in texts:
        count += 1
        item = words(text)
        if item in public:
            exact.add(item)
        common.update(spans.intersection(phrases(item)))
    return dict(
        workshop_texts=count,
        exact_public_units=len(exact),
        common_five_word_spans=len(common),
        public_five_word_spans=len(spans),
    )


def check(folder):
    raw = (folder / "manifest.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == WORKSHOP, "Workshop identity mismatch")
    files = json.loads(raw)["files"]
    public = {words(t.question) for t in panel()}
    public.update(words(c.text) for t in panel() for c in t.cards)
    result = dict(manifest=WORKSHOP, public_units=len(public), script=sha(Path(__file__)), scope="5L lexical only")
    for name in ("train.jsonl", "validation.jsonl", "books.jsonl"):
        data = (folder / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == files[name], "Workshop file mismatch")
        rows = map(json.loads, data.splitlines())
        texts = (
            (r["text"] for row in rows for r in row["records"]) if name == "books.jsonl" else (r["text"] for r in rows)
        )
        result[name] = screen(texts, public)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workshop", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = check(args.workshop)
    with args.output.open("xb") as out:
        out.write(encode(report))
    print(report)
