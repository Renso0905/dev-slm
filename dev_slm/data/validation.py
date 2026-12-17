"""Ordinary validation identity, independent of the runtime's in-memory row list."""

import hashlib
import json
import struct

import numpy as np

from dev_slm.data.development_sources import TOKENIZER

RECIPE = "ordinary-v1"


class Population:
    def __init__(self, tok):
        self.ordered = hashlib.sha256(b"ordinary-v1\0")
        self.tensors = hashlib.sha256()
        self.documents = self.targets = 0
        self.tok = tok

    def observe(self, key, ids, batch=None):
        ids = tuple(ids[:1020])
        if len(ids) < 129 or any(i < 16 and i != 11 or i >= 8192 for i in ids):
            raise ValueError("Invalid validation tokens")
        name = key.encode("utf8")
        self.ordered.update(struct.pack("<I", len(name)) + name + struct.pack("<I", len(ids)))
        self.ordered.update(np.asarray(ids, dtype="<u2").tobytes())
        # Independent reference for the ordinary causal row, including pad and EOS.
        x = np.full((1, 1024), self.tok.pad_id, dtype="<i8")
        y = np.full((1, 1024), -100, dtype="<i8")
        x[0, : len(ids) + 4] = (*ids[:96], *self.tok.reg_ids, *ids[96:])
        y[0, :95] = ids[1:96]
        y[0, 99 : len(ids) + 4] = (*ids[96:], self.tok.eos_id)
        if batch is not None:
            if (
                batch.mode != "causal_ntp"
                or batch.prefix_len is not None
                or not np.array_equal(batch.input_ids, x)
                or not np.array_equal(batch.ntp_labels, y)
            ):
                raise ValueError("Validation input, label or mask drift")
            x, y = batch.input_ids, batch.ntp_labels
        for tensor in (x, y):
            self.tensors.update(np.asarray(tensor, dtype="<i8").tobytes())
        self.documents += 1
        self.targets += int((y != -100).sum())

    def result(self):
        if not self.documents:
            raise ValueError("No validation population")
        return dict(
            recipe=RECIPE,
            tokenizer=TOKENIZER,
            documents=self.documents,
            targets=self.targets,
            ordered=self.ordered.hexdigest(),
            tensors=self.tensors.hexdigest(),
        )


def reference(root, tok):
    """Stream independently from files bound by the candidate manifest."""
    ids = np.memmap(root / "index/content.bin", dtype="<u2", mode="r")
    ref = Population(tok)
    seen = set()
    with (root / "index/documents.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            d = json.loads(line)
            if d["split"] != "validation" or d["provider"] not in ("wiki", "tiny", "simple") or d["n"] < 129:
                continue
            start = d["offset"]
            tokens = ids[start : start + d["n"]].tolist()
            if d["document"] in seen or start < 0 or len(tokens) != d["n"] or tokens != tok.encode(d["text"]):
                raise ValueError("Validation index drift")
            seen.add(d["document"])
            ref.observe(d["document"], tokens)
    return ref.result()
