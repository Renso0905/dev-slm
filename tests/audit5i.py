"""Read-only, development diagnostics on the pinned 5H ancestor. No candidate is built."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dev_slm.data.corpus import lines, sha
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.forward_replay import QUARANTINED_GROUPS, filtered, pack
from dev_slm.data.validation import reference
from dev_slm.data.worlds import Book, WorldGenerator
from dev_slm.eval.development_review import variant
from dev_slm.eval.generalization import audit
from dev_slm.eval.world_probes import goal_use
from dev_slm.memory.library import Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development_runtime import ordinary


class Sentinel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.core = SimpleNamespace(unmerge_entry_lora=lambda: None)

    def forward_logits(self, x, num_loops):
        return (self.anchor.reshape(1, 1, 1),)


def validate(root, tok):
    expected = reference(root, tok)
    records = []
    content = np.memmap(root / "index/content.bin", dtype="<u2", mode="r")
    for d in lines(root / "index/documents.jsonl"):
        if d["provider"] in ("wiki", "simple", "tiny") and d["split"] == "validation" and d["n"] >= 129:
            off = d["offset"]
            m = SimpleNamespace(document=d["document"], split=d["split"], replay=False)
            records.append((m, tuple(content[off : off + d["n"]].tolist()), None))
    dup = records.copy()
    dup[425] = records[0]
    assert len(records[425][1]) == len(records[0][1])
    with patch("torch.nn.functional.cross_entropy", lambda x, y, reduction: (y != -100).sum().float()):
        for k, rows in (("partial", records[:1]), ("duplicate", dup), ("reordered", records[::-1]), ("clean", records)):
            try:
                result = ordinary(Sentinel(), tok, SimpleNamespace(validation=rows, monitor=expected))
            except ValueError as ex:
                assert k != "clean" and "population drift" in str(ex)
            else:
                assert k == "clean" and result == (1.0, 555242)
    return dict(reference=expected, rejected=["partial", "duplicate", "reordered"], sentinel=True)


def replay(root, tok):
    rows = filtered(root / "replay/forward.json", tok)
    return check_masks(root, tok, rows, QUARANTINED_GROUPS)


def check_masks(root, tok, rows, expected_groups):
    slots = {w["id"]: w for w in lines(root / "schedule.jsonl") if w["source"] == "replay"}
    plan, report = pack(rows, list(slots))
    assert report["groups"] == expected_groups
    suites = defaultdict(Counter)
    for w in plan:
        layout = slots[w["id"]]["layout"]
        docs = [rows[i] for i in w["records"]]
        seq = [tuple(d["ids"]) for d in docs]
        obs = Observation(
            Book(Scope(str(w["id"]), "train"), ()), seq[0], "replay", layout, False, segments=tuple(seq[1:])
        )
        actual = collate([obs], tok).stats["scored"]
        counts = Counter()
        for j, d in enumerate(docs):
            n = d["n"]
            targets = [max(0, n - a) if j else n - 95 - a + (95 - a if layout == "causal_ntp" else 0) for a in range(4)]
            counts.update(dict(enumerate(targets)))
            s = suites[d["suite"]]
            s.update(dict(occurrences=1, content=n, **{f"head{a + 1}": v for a, v in enumerate(targets)}))
        assert actual == [counts[a] for a in range(4)]
    report.pop("exposures")
    return dict(**report, windows=len(plan), suites=suites)


def lengths(tok):
    out = audit(tok, 1701, 128)
    assert out["length_matched_pairs"] == out["fixed_goal_pairs"] == out["support_present"] == 2048
    assert not out["shortcut_alarm"]
    gen = WorldGenerator(1701)
    checked = 0
    for domain in range(4):
        for j in range(128):
            pairs = list(goal_use(gen.world(domain, j)))
            for a, b in zip(pairs[::2], pairs[1::2], strict=True):
                for level in range(3):
                    for style in (False, True):
                        prompts = [variant(p, style, level).request.prompt for p in (a, b)]
                        assert len({len(tok.encode(p)) for p in prompts}) == 1
                        checked += 1
    return dict(out, style_level_pairs=checked)


if __name__ == "__main__":
    assert sys.modules["entailment_lab"] is None
    root, out = map(Path, sys.argv[1:])
    assert sha(root / "manifest.json") == "e5063cfcf811c284c6c11fa0ec1eff78849c4e13f33e59a0b982be65c2d61c52"
    files = json.loads((root / "manifest.json").read_bytes())["files"]
    for name in ("index/tokenizer.json", "index/documents.jsonl", "index/content.bin", "schedule.jsonl"):
        assert sha(root / name) == files[name]
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    for key, fn in (
        ("monitor", lambda: validate(root, tok)),
        ("packing", lambda: replay(root, tok)),
        ("lengths", lambda: lengths(tok)),
    ):
        result = fn()
        print(key, result, flush=True)
        (out / f"{key}.json").write_text(json.dumps(result, indent=2))
