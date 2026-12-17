"""Fail-closed document admission. Mixed-shard histograms are inventory only."""

import hashlib
import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dev_slm.data.leakage_filter import HELD_OUT_CHAIN_SPECS, ZeroLeakageParaphraseFilter, extract_lexical_terms

TOKENIZER = "e6b503a3649605c95c2abe78ef885ef56a53e29e6b6adf429277212d777ef01c"
FILTER = ZeroLeakageParaphraseFilter(HELD_OUT_CHAIN_SPECS)
SCHEMA = "development-document-v1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root):
    result = {}
    for name in ("dev500m_v3_v8k", "dev100m_v3_v8k_stage2"):
        folder = root / "shards" / name
        for part in ("phase_a", "phase_b", "phase_c") if name.startswith("dev500") else ("",):
            directory = folder / part
            path = directory / "manifest.json"
            key = f"{name}/{part}"
            if not path.is_file():
                result[key] = {"missing": True}
                continue
            m = json.loads(path.read_text())
            files = {file: sha(directory / file) for file in m["train_shards"] + m["val_shards"]}
            result[key] = dict(
                manifest=sha(path),
                files=files,
                tokenizer=sha(folder / "tokenizer.json"),
                source_histogram=m["extra"]["source_tokens"],
                replay=m["replay_ratio"],
                validation=m["val_tokens"],
                spacing=m["extra"]["min_chain_spacing_tokens"],
                eligible=False,
                reason="No document offsets, split lineage or replay ledger",
            )
    return result


@dataclass(frozen=True)
class Document:
    schema: str
    source: str
    purpose: str
    dataset_sha256: str
    file_sha256: str
    text_sha256: str
    tokenizer_sha256: str
    document: str
    family: str
    seed_group: str
    template: str
    split: str
    offset: int
    usable: int
    replay: bool
    filter_version: str = "53-v1"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def chains(text):
    terms = extract_lexical_terms(text)
    found = set()
    for chain in HELD_OUT_CHAIN_SPECS:
        for a, b in zip(chain.nodes, chain.nodes[1:]):
            if a in terms and b in terms:
                if terms.index(a) > terms.index(b):
                    raise ValueError("Reverse pair")
                found.add(chain.chain_id)
    return found


class Admission:
    """Pin trusted source releases independently of the proposed row manifest.

    Each (release digest, original document id) maps to its authorized source,
    purpose, exact original UTF8 digest and split. Reserve validation first.
    """

    def __init__(self, tok, approved):
        self.tok = tok
        self.approved = dict(approved)
        self.split = {}
        self.exact = set()
        self.spans = {}
        self.shingles = defaultdict(set)
        self.words = []
        self.last = {}
        self.rows = defaultdict(list)
        self.validation = []
        self.verified = []
        self._identity = None

    def admit(self, m, text, ids):
        if self._identity is not None:
            raise ValueError("Closed document index")
        expected = self.approved.get((m.dataset_sha256, m.document))
        raw = hashlib.sha256(text.encode()).hexdigest()
        if (
            m.schema != SCHEMA
            or m.filter_version != "53-v1"
            or m.tokenizer_sha256 != TOKENIZER
            or m.purpose not in ("english", "dialogue", "replay")
            or m.split not in ("validation", "train")
            or expected != (m.source, m.purpose, raw, m.split)
            or raw != m.text_sha256
            or m.replay != (m.purpose == "replay")
            or m.replay != (m.source == "wpc_forward")
            or m.split == "validation"
            and (self.rows or m.purpose != "english")
            or m.split == "train"
            and not self.validation
        ):
            raise ValueError("Unauthorized document, split or replay")
        ids = tuple(ids)
        if (
            not ids
            or m.offset < 0
            or m.usable != len(ids)
            or tuple(self.tok.encode(text)) != ids
            or not FILTER.is_safe_document(text)
            or any(x < 16 and x != 11 for x in ids)
        ):
            raise ValueError("Filtered or incorrect original IDs")
        related = chains(text)
        # One occurrence at most per chain in one row. Enforce spacing on actual token positions.
        terms = extract_lexical_terms(text)
        for ch in HELD_OUT_CHAIN_SPECS:
            if ch.chain_id in related and sum(terms.count(node) for node in ch.nodes) > 2:
                raise ValueError("Repeated chain inside a document")
        if related and not m.replay:
            raise ValueError("Unattributed chain")
        groups = [(k, getattr(m, k)) for k in ("document", "family", "seed_group", "template")]
        if any(not g[1] or self.split.get(g, m.split) != m.split for g in groups):
            raise ValueError("Split contamination")
        norm = normalize(text)
        if norm in self.exact or ids in self.exact:
            raise ValueError("Duplicate document")
        spans = {ids[i : i + 32] for i in range(len(ids) - 31)}
        if any(self.spans.get(span, m.split) != m.split for span in spans):
            raise ValueError("Duplicated span")
        words = norm.split()
        grams = {tuple(words[i : i + 3]) for i in range(len(words) - 2)} or {tuple(words)}
        candidates = set().union(*(self.shingles.get(x, ()) for x in grams))
        if any(len(grams & self.words[i]) >= 0.8 * len(grams | self.words[i]) for i in candidates):
            raise ValueError("Near duplicate")
        self.split.update(dict.fromkeys(groups, m.split))
        self.exact.update([norm, ids])
        if m.split == "validation":
            self.spans.update(dict.fromkeys(spans, m.split))
        for x in grams:
            self.shingles[x].add(len(self.words))
        self.words.append(grams)
        pool = self.validation if m.split == "validation" else self.rows[m.purpose]
        pool.append((m, ids, related))

    def load(self, m, dataset, file, text):
        if sha(dataset) != m.dataset_sha256 or sha(file) != m.file_sha256:
            raise ValueError("Dataset or shard digest mismatch")
        if m.offset < 0 or m.usable < 1:
            raise ValueError("Invalid offsets")
        ids = np.fromfile(file, dtype="<u2", count=m.usable, offset=2 * m.offset).tolist()
        self.admit(m, text, ids)
        self.verified.append(m)

    def identity(self):
        from dataclasses import asdict

        from dev_slm.train.development import Pilot, digest

        if self._identity is None:
            all_rows = [*self.validation, *(row for pool in self.rows.values() for row in pool)]
            if (
                not self.validation
                or len(self.verified) != len(all_rows)
                or any(len(self.rows[k]) < Pilot().sources[k] for k in ("english", "dialogue", "replay"))
                or any(len(ids) < 1020 for _, ids, _ in all_rows)
            ):
                raise ValueError("Insufficient verified documents")
            self._identity = dict(
                schema=SCHEMA,
                documents=digest([asdict(m) for m, _, _ in all_rows]),
                tokenizer=TOKENIZER,
                config=Pilot().identity,
            )
        return self._identity.copy()

    def sample(self, window):
        m, ids, related = self.rows[window["source"]][window["cursor"]]
        if m.split != "train" or m.purpose != window["source"] or len(ids) < 1020:
            raise ValueError("Ineligible or short document")
        pos = (window["id"] - 1) * 1024
        if any(pos - self.last.get(key, -1536) < 1536 for key in related):
            raise ValueError("Chain spacing")
        self.last.update(dict.fromkeys(related, pos + 1023))
        return m, ids


def reviewed_index(folder, approval_sha256, tok):
    """Read a separate immutable release. The approval ledger must be pinned out of band."""
    from dev_slm.memory.library import tokenizer_id

    approved_path = folder / "approved.json"
    if not approval_sha256 or sha(approved_path) != approval_sha256 or sha(folder / "tokenizer.json") != TOKENIZER:
        raise ValueError("Unpinned release")
    if tokenizer_id(tok) != tokenizer_id(type(tok).load(folder / "tokenizer.json")):
        raise ValueError("Incompatible tokenizer")
    release = json.loads(approved_path.read_bytes())
    if release["schema"] != SCHEMA or release["index_sha256"] != sha(folder / "documents.jsonl"):
        raise ValueError("Unapproved document manifest")
    approved = {}
    for a in release["documents"]:
        key = (a["dataset_sha256"], a["document"])
        if key in approved or a["use"] not in ("filtered_prose", "forward_only"):
            raise ValueError("Duplicate or unauthorized origin")
        if (a["use"] == "forward_only") != (a["purpose"] == "replay"):
            raise ValueError("Replay attribution")
        approved[key] = (a["source"], a["purpose"], a["text_sha256"], a["split"])
    index = Admission(tok, approved)
    checked = set()
    with (folder / "documents.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            m = Document(**json.loads(line))
            for key in (m.dataset_sha256, m.file_sha256, m.text_sha256):
                if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                    raise ValueError("Invalid object digest")
            # Fixed content-addressed paths only. No path or source text in the controller.
            for key, suffix in ((m.dataset_sha256, ".source"), (m.file_sha256, ".bin"), (m.text_sha256, ".txt")):
                path = folder / (key + suffix)
                if path.resolve().parent != folder.resolve() or path not in checked and sha(path) != key:
                    raise ValueError("Invalid object")
                checked.add(path)
            if m.offset < 0 or m.usable < 1020:
                raise ValueError("Ineligible offset or length")
            text = (folder / (m.text_sha256 + ".txt")).read_bytes().decode()
            ids = np.fromfile(folder / (m.file_sha256 + ".bin"), dtype="<u2", offset=2 * m.offset, count=m.usable)
            index.admit(m, text, ids.tolist())
            index.verified.append(m)
    index.identity()
    return index
