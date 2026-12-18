"""Offline, review-only experience catalog. Rebuild every row to verify it."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np

from dev_slm.data.development_sources import TOKENIZER, normalize, sha
from dev_slm.data.overlap import grams, spans
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import SKILLS, digest

from .generator import SEED, VERSION, catalog, encode, generate, seed_for, sources

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "configs/phase5k.json"
DESIGN = "6217ba1f75b88982257d5fa8a93ca9bf2f36bde9779d4d2a7d8e27f376b74083"
FILES = ("train.jsonl", "validation.jsonl", "books.jsonl", "lineage.jsonl", "samples.md")


def inputs(tokenizer):
    if sha(tokenizer) != TOKENIZER:
        raise ValueError("Wrong tokenizer")
    spec = json.loads(SPEC.read_bytes())
    if digest(spec) != DESIGN or [s["id"] for s in spec["skills"]] != SKILLS:
        raise ValueError("Unknown capability design")
    for i, row in enumerate(spec["skills"]):
        if row["sources"] != sources(i):
            raise ValueError("Controller drift")
    return DevelopmentalTokenizer.load(tokenizer)


def code():
    files = sorted((ROOT / "dev_slm").rglob("*.py")) + sorted(Path(__file__).parent.glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def line(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


class Overlap:
    """Index the reserved partition first. Use full set comparison after prefix filtering."""

    def __init__(self):
        self.raw = set()
        self.tokens = set()
        self.reserved = set()
        self.index = defaultdict(list)
        self.ngrams = []
        self.started = False

    def add(self, text, ids, split):
        if split == "train":
            self.started = True
        elif self.started or split != "validation":
            raise ValueError("Invalid split order")
        raw = digest(normalize(text))
        tokens = digest(ids)
        if raw in self.raw or tokens in self.tokens:
            raise ValueError("Duplicate normalized text or IDs")
        self.raw.add(raw)
        self.tokens.add(tokens)
        seq = spans(np.asarray(ids, dtype="<u2"))
        tri = grams(text)
        keys = sorted(tri)[: len(tri) // 5 + 1]
        if split == "validation":
            self.reserved.update(seq)
            for k in keys:
                self.index[k].append(len(self.ngrams))
            self.ngrams.append(tri)
        else:
            if not self.reserved.isdisjoint(seq):
                raise ValueError("Shared reserved 32-token span")
            for j in {j for k in keys for j in self.index.get(k, ())}:
                other = self.ngrams[j]
                if 9 * len(tri & other) >= 4 * (len(tri) + len(other)):
                    raise ValueError("Reserved trigram near match")


def targets(n, layout):
    if not 129 <= n <= 1020 or layout not in ("prefix_lm", "causal_ntp"):
        raise ValueError("Invalid standalone row")
    return [n - 94 - a + (96 - a if layout == "causal_ntp" else 0) for a in range(1, 5)]


def describe(e, tok, ids):
    a = e.address
    layout = "prefix_lm" if seed_for("layout", a.family) % 4 == 0 else "causal_ntp"
    source = sources(a.skill)[seed_for("source", a.family) % len(sources(a.skill))]
    size = sum(len(encode(tok, r.text)) for r in e.records)
    if size > 96:
        raise ValueError("Oversized book")
    if e.records:
        prefix = tuple(tok.encode(e.text[: e.evidence_start].rstrip()))
        if ids[: len(prefix)] != prefix or not 124 <= len(prefix) < 230:
            raise ValueError("Location must be predicted in the second chunk")
    return dict(
        **asdict(a),
        world=a.world,
        family=a.family,
        generator=VERSION,
        seed=seed_for(a.family),
        template=f"{SKILLS[a.skill]}/{e.scene.style if a.split == 'train' else 'visitor'}",
        edit=a.edit,
        domain=e.scene.site,
        mode=e.mode,
        source=source,
        layout=layout,
        token_count=len(ids),
        text_sha256=hashlib.sha256(e.text.encode()).hexdigest(),
        tokens_sha256=digest(ids),
        book_ids=size,
        book_sha256=digest([asdict(r) for r in e.records]),
        standalone_targets=targets(len(ids), layout),
    )


def export(tok, write):
    scan = Overlap()
    parts = defaultdict(Counter)
    levels = defaultdict(Counter)
    modes = Counter()
    groups = {}
    assignments = Counter()
    book_texts = set()
    seen_samples = set()
    idsizes = []
    near = Counter()
    write(
        "samples.md", b"# Local 5L samples\n\nTraining candidates and scoped source records. No evaluation material.\n"
    )
    for pos, a in enumerate(catalog(), 1):
        e = generate(a)
        ids = encode(tok, e.text)
        info = describe(e, tok, ids)
        scan.add(e.text, ids, a.split)
        # Keep only public text in each language stream. Sidecars have no scoring keys.
        write(a.split + ".jsonl", line(dict(text=e.text)))
        write("books.jsonl", line(dict(world=a.world, records=[asdict(r) for r in e.records])))
        write("lineage.jsonl", line(info))
        name = SKILLS[a.skill]
        levels[f"{name}/{a.level}"][a.split] += 1
        stat = parts[a.split]
        stat.update(
            rows=1,
            content=len(ids),
            books=int(bool(e.records)),
            records=len(e.records),
            book_ids=info["book_ids"],
            padding=1020 - len(ids),
        )
        stat.update({f"head{j}": n for j, n in enumerate(info["standalone_targets"], 1)})
        modes[e.mode] += 1
        if a.variant == 0:
            groups[a.family] = e
        else:
            sibling = groups.pop(a.family)
            if a.edit == "assignment":
                if sibling.text[: sibling.evidence_start] != e.text[: e.evidence_start] or sibling.scene != e.scene:
                    raise ValueError("Edited local evidence")

                def places(episode):
                    return {
                        r.key: r.text.split()[-1]
                        for r in episode.records
                        if r.key in ("extra", "place") and r.version == (2 if episode.mode == "revision" else 1)
                    }

                old, new = places(sibling), places(e)
                if old["place"] != new["extra"] or old["extra"] != new["place"] or old["place"] == new["place"]:
                    raise ValueError("Assignment did not switch")
                if sibling.text.replace(old["place"].rstrip("."), new["place"].rstrip(".")) != e.text:
                    raise ValueError("Unrelated changes in assignment pair")
                assignments[e.mode] += 1
            elif sibling.records != e.records or sibling.scene.flip == e.scene.flip:
                raise ValueError("Uncontrolled skill edit")
            other = grams(sibling.text)
            own = grams(e.text)
            if 9 * len(other & own) >= 4 * (len(other) + len(own)):
                near[a.split] += 1
        if a.split == "train":
            idsizes.append(len(ids))
            for r in e.records:
                book_texts.add(normalize(r.text))
            k = (a.skill, a.level, e.mode)
            if k not in seen_samples:
                seen_samples.add(k)
                sample = f"\n## {name} · {a.level} · {e.mode}\n\n{a.world}\n\n{e.text}\n"
                for r in e.records:
                    sample += f"\n- {r.uid} · {r.text}"
                write("samples.md", (sample + "\n").encode())
        if pos % 5000 == 0:
            print("Checked", pos, flush=True)
    if groups or len(levels) != 39 or any(50 * v["validation"] < sum(v.values()) for v in levels.values()):
        raise ValueError("Unpaired family or missing reserve")
    if parts["train"]["rows"] != 40000 or parts["validation"]["rows"] != 1000:
        raise ValueError("Wrong corpus size")
    return dict(
        splits=parts,
        skill_windows=levels,
        scenes=modes,
        unique_book_texts=len(book_texts),
        train_length_range=[min(idsizes), max(idsizes)],
        unique_texts=len(scan.raw),
        unique_token_streams=len(scan.tokens),
        reserved_spans=len(scan.reserved),
        cross_split_flags=0,
        within_family_similar_pairs=near,
        assignment_pairs=assignments,
    )


def manifest(tokenizer, folder, *, verify=False):
    tok = inputs(tokenizer)
    package = code()
    if not verify:
        folder.mkdir(parents=True)
    hashes = {name: hashlib.sha256() for name in FILES}
    with ExitStack() as stack:
        files = {k: stack.enter_context((folder / k).open("rb" if verify else "xb")) for k in FILES}

        def write(k, raw):
            hashes[k].update(raw)
            if verify:
                if files[k].read(len(raw)) != raw:
                    raise ValueError(f"Candidate drift in {k}")
            else:
                files[k].write(raw)

        summary = export(tok, write)
        if verify and any(f.read(1) for f in files.values()):
            raise ValueError("Extra candidate data")
    if package != code():
        raise ValueError("Code changed during construction")
    result = dict(
        schema=VERSION,
        seed=SEED,
        design=DESIGN,
        code=package,
        tokenizer=TOKENIZER,
        files={k: h.hexdigest() for k, h in hashes.items()},
        summary=summary,
        training_authorized=False,
        use="review_only",
        phase6="hold",
        legacy_replay=False,
    )
    path = folder / "manifest.json"
    if verify:
        if path.read_bytes() != line(result) or {p.name for p in folder.iterdir()} != set(FILES) | {"manifest.json"}:
            raise ValueError("Wrong file set or manifest")
    else:
        with path.open("xb") as out:
            out.write(line(result))
    print("Manifest", sha(path), summary["splits"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    manifest(**vars(parser.parse_args()))
