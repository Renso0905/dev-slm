"""Read a pinned Phase 5 candidate. Independent review and pilot authorization are separate."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dev_slm.data import replay5j
from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.data.development_stream import Observation
from dev_slm.data.events import scene
from dev_slm.data.worlds import Book
from dev_slm.memory.library import Scope, tokenizer_id
from dev_slm.train.development import Pilot, digest

SCHEMA = "unified-corpus-v10"


def verify_inventory(root, tok, release):
    from dev_slm.data.forward_replay import verify_replay

    if release["schema"] == replay5j.REVIEW:
        if release["parent"] != replay5j.PARENT or release["training"] is not False or release["review"] != "candidate":
            raise ValueError("Invalid review-only release")
        return replay5j.verify_review(root, tok, release["inventory"])
    if release["schema"] != SCHEMA:
        raise ValueError("Unknown release")
    return verify_replay(root, tok, release["inventory"])


def verify_files(root, release):
    """Require exact paths and hashes, including every actual training input."""
    if release["schema"] == replay5j.REVIEW:
        replay5j.inherited(release["files"])
    required = {
        "index/tokenizer.json",
        "index/content.bin",
        "index/documents.jsonl",
        "index/windows.jsonl",
        "replay/units.json",
        "replay/exposure.json",
        "replay/forward.json",
        "replay/schedule.json",
        "schedule.jsonl",
    }
    required.update(f"{folder}/{n}.jsonl" for folder in ("books", "worlds") for n in range(6))
    required.update(f"worlds/{n}.bin" for n in range(6))
    if (
        release["schema"] not in (SCHEMA, replay5j.REVIEW)
        or release.get("inventory") != release["files"].get("replay/units.json")
        or release["config"] != Pilot().identity
        or release["files"].get("index/tokenizer.json") != TOKENIZER
        or not required.issubset(release["files"])
    ):
        raise ValueError("Incomplete corpus release")
    for name, expected in release["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Changed corpus file: {name}")
    from dev_slm.eval.generalization import protocol

    plan = root / "audit/confirmation-final.json"
    code = {p.as_posix(): sha(p) for p in Path("dev_slm").rglob("*.py")}
    if (
        release["files"].get("audit/confirmation-final.json") != sha(plan)
        or release["implementation"] != code
        or release["protocol"] != sha(plan)
        or protocol() != json.loads(plan.read_bytes())
        or release["refinement"] != sha("configs/phase5c.json")
        or release["criteria"] != sha("configs/phase5b.json")
        or release["config_file"] != sha("configs/unified_2m_pilot.json")
    ):
        raise ValueError("Controller, protocol or threshold drift")
    if sha(Path(__file__).with_name("workshop.py")) != release["generator"]:
        raise ValueError("Workshop revision mismatch")


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def validate_pack(lengths):
    if not lengths or lengths[0] < 129 or min(lengths) < 1 or sum(lengths) > 1020:
        raise ValueError("Invalid independent segment budget")


class PackedCorpus:
    """Use for frozen checks by default. Only an independently pinned ledger unlocks identity()."""

    def __init__(self, root, tok, *, approval_sha256=None):
        self.root = Path(root).resolve()
        root = self.root
        self.last = {}
        self.tokenizer = tok
        manifest = root / "manifest.json"
        release = json.loads(manifest.read_bytes())
        self.review_only = release["schema"] == replay5j.REVIEW
        if self.review_only and approval_sha256 is not None:
            raise PermissionError("Review-only replay cannot be approved")
        verify_files(root, release)
        self.digest = sha(manifest)
        self.approval = approval_sha256
        if approval_sha256 is not None:
            path = root / "reviewed.json"
            if sha(path) != approval_sha256 or json.loads(path.read_bytes()) != {
                "release": self.digest,
                "decision": "approved",
                "schema": SCHEMA,
            }:
                raise ValueError("Missing or mismatched independent review")
        if tokenizer_id(tok) != tokenizer_id(type(tok).load(root / "index/tokenizer.json")):
            raise ValueError("Wrong tokenizer")
        from dev_slm.data.validation import reference

        self.monitor = reference(root, tok)
        if self.monitor != release.get("monitor"):
            raise ValueError("Validation release mismatch")
        self.slots = {w["id"]: w for w in lines(root / "schedule.jsonl")}
        if set(self.slots) != set(range(1, 97665)):
            raise ValueError("Missing curriculum address")
        self.ids = np.memmap(root / "index/content.bin", mode="r", dtype="<u2")
        self.docs = {}
        self.validation = []
        families = {}
        offset = 0
        for d in lines(root / "index/documents.jsonl"):
            if (
                d["id"] in self.docs
                or d["offset"] != offset
                or d["n"] < 1
                or d["split"] not in ("train", "validation")
                or families.setdefault(d["family"], d["split"]) != d["split"]
                or hashlib.sha256(d["text"].encode()).hexdigest() != d["clean"]
            ):
                raise ValueError("Invalid source document")
            offset += d["n"]
            self.docs[d["id"]] = (d["offset"], d["n"], d["split"], d["kind"])
            if d["split"] == "validation" and d["provider"] in ("simple", "tiny", "wiki") and d["n"] >= 129:
                m = SimpleNamespace(document=d["document"], split="validation", replay=False)
                self.validation.append((m, tuple(self.ids[d["offset"] : offset].tolist()), set()))
        if offset != len(self.ids) or not self.validation:
            raise ValueError("Missing content or validation")
        self.parts = {}
        used = set()
        counts = Counter()
        for w in lines(root / "index/windows.jsonl"):
            number = w["id"]
            purpose = "dialogue" if w["kind"] in ("task", "soda") else "english"
            if number in self.parts or w["source"] != purpose or self.slots[number]["source"] != purpose:
                raise ValueError("External slot mismatch")
            lengths = []
            for idx in w["parts"]:
                _, size, split, kind = self.docs[idx]
                if idx in used or split != "train" or kind != w["kind"]:
                    raise ValueError("Repeated or reserved record")
                lengths.append(size)
                used.add(idx)
            validate_pack(lengths)
            if sum(lengths) != w["n"]:
                raise ValueError("External token count")
            self.parts[number] = w["parts"]
            counts[w["kind"]] += 1
        if used != {i for i, d in self.docs.items() if d[2] == "train"} or counts != dict(
            task=1953, soda=4883, tiny=4883, simple=9766, explain=6000, describe=3767
        ):
            raise ValueError("Published source drift")
        verify_inventory(root, tok, release)
        self.replay = {}
        data = json.loads((root / "replay/forward.json").read_bytes())
        last = {}
        for w in json.loads((root / "replay/schedule.json").read_bytes()):
            num = w["id"]
            if num in self.replay or self.slots[num]["source"] != "replay" or (len(self.replay) + 1) * 50 > num:
                raise ValueError("Replay quota failure")
            docs = [data[i] for i in w["records"]]
            validate_pack([len(d["ids"]) for d in docs])
            if len(set(w["records"])) != len(docs) or any(d["split"] != "train" for d in docs):
                raise ValueError("Unauthorized repetition")
            for d in docs:
                key = d["chain"]
                if key:
                    pos = (num - 1) * 1024
                    if pos - last.get(key, -1536) < 1536:
                        raise ValueError("Replay spacing")
                    last[key] = pos + 1023
            self.replay[num] = tuple(tuple(d["ids"]) for d in docs)
        self.conversations = {}
        self.worlds = {}
        for n in range(6):
            tokens = np.memmap(root / f"worlds/{n}.bin", mode="r", dtype="<u2")
            offset = 0
            for d, book in zip(lines(root / f"worlds/{n}.jsonl"), lines(root / f"books/{n}.jsonl"), strict=True):
                w = d["window"]
                ids = tokens[offset : offset + d["n"]].tolist()
                if (
                    d["offset"] != offset
                    or len(ids) != d["n"]
                    or d["split"] != book["split"]
                    or d["family"] != book["scope"]["world"]
                    or w["id"] != book["id"]
                    or hashlib.sha256(d["text"].encode()).hexdigest() != d["sha256"]
                    or digest([w, d["text"], ids, dict(scope=book["scope"], records=book["records"])])
                    != d["fingerprint"]
                ):
                    raise ValueError("Changed text, IDs, metadata or records")
                offset += d["n"]
                if d["split"] == "validation":
                    if w["id"] in self.slots or book["scope"]["split"] == "train" or not book["records"]:
                        raise ValueError("Invalid book reservation")
                    continue
                if d["split"] != "train" or book["scope"]["split"] != "train" or w != self.slots[w["id"]]:
                    raise ValueError("Unknown slot metadata")
                num = w["id"]
                if (
                    num in self.worlds
                    or self.slots[num]["source"] != w["source"]
                    or num in self.parts
                    or num in self.replay
                ):
                    raise ValueError("World address mismatch")
                self.worlds[num] = d["fingerprint"]
                if w["source"] == "dialogue":
                    self.conversations[num] = w["conversation"]
            if offset != len(tokens):
                raise ValueError("Trailing tokens")
        if (
            len(self.worlds) != 64459
            or len(self.replay) != 1953
            or set(self.conversations.values()) != set(range(2931))
            or len(self.conversations) != 2931
        ):
            raise ValueError("Incomplete development schedule")

    def identity(self):
        if self.review_only or not self.approval:
            raise PermissionError("Candidate only. Independent release review required")
        return dict(
            schema=SCHEMA,
            config=Pilot().identity,
            release=self.digest,
            approval=self.approval,
            monitor=self.monitor.copy(),
        )

    def observe(self, window, tok):
        number = window["id"]
        slot = self.slots[number]
        if tok is not self.tokenizer or any(
            window[k] != slot[k] for k in ("world", "source", "cursor", "retrieval", "memory", "layout")
        ):
            raise ValueError("Sampler or tokenizer drift")
        if number in self.worlds:
            request = dict(window, prefix=window["layout"] == "prefix_lm")
            if number in self.conversations:
                request["conversation"] = self.conversations[number]
            if set(request) != set(slot):
                raise ValueError("Unknown request field")
            a = scene(request, tok)
            if request == slot and a.fingerprint(request) != self.worlds[number]:
                raise ValueError("Non-reproducible lesson")
            return a.public(request)
        else:
            book = Book(Scope(f"local-{number}", "train"), ())
            if number in self.replay:
                parts = self.replay[number]
            else:
                segments = []
                for idx in self.parts[number]:
                    off, size, _, _ = self.docs[idx]
                    segments.append(tuple(self.ids[off : off + size].tolist()))
                parts = tuple(segments)
        return Observation(book, parts[0], window["source"], window["layout"], window["memory"], segments=parts[1:])
