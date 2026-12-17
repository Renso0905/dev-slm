"""Reconcile the offline audit to the candidate and check real masks at all replay slots."""

import json
import sys
from collections import Counter
from pathlib import Path

from audit5i import check_masks, validate

from dev_slm.data import replay5j
from dev_slm.data.corpus import sha, verify_files
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import atomic


def check(root, proof, request, audit):
    assert sys.modules["entailment_lab"] is None
    release = json.loads((root / "manifest.json").read_bytes())
    assert release["schema"] == replay5j.REVIEW and release["training"] is False
    verify_files(root.resolve(), release)
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    data = replay5j.inputs(request, audit, tok)
    assert data == json.loads((root / "replay/units.json").read_bytes())
    trace = replay5j.pinned(audit / "trace.json", replay5j.TRACE)
    retained = {(v["suite"], v["id"]): v for v in data["units"]}
    counts = Counter()
    for row in trace["units"]:
        key = row["suite"], row["id"]
        if row["group_result"] != "matched":
            assert key not in retained
            counts["partial_" + row["result"]] += 1
        elif key == ("lrffc", 402):
            assert key not in retained and retained["lrffc", 65]["sha256"] == row["sha256"]
            counts["duplicate"] += 1
        else:
            v = retained[key]
            assert row["result"] == "direct" and v["sha256"] == row["sha256"] and v["group"] == row["group"]
            assert v["split"] == ("validation" if v["family"] == "intraverbal-6" else row["split"])
            counts[v["split"]] += 1
    assert counts == dict(partial_direct=172, partial_withheld=584, duplicate=1, train=1002, validation=47)
    rows = replay5j.reconstruct(data, tok)
    results = check_masks(root, tok, rows, replay5j.GROUPS)
    assert results["schedule"] == replay5j.SCHEDULE
    for suite, scores in results["suites"].items():
        for split in ("train", "validation"):
            scores[split + "_units"] = sum(v["suite"] == suite and v["split"] == split for v in data["units"])
            scores[split + "_groups"] = sum(v["suite"] == suite and v["split"] == split for v in rows)
    acc = json.loads((proof / "accounting.json").read_bytes())
    assert acc["release"] == sha(root / "manifest.json")
    for k in ("content", "head1", "head2", "head3", "head4"):
        assert sum(v[k] for v in results["suites"].values()) == acc["by_source"]["replay"][k]
    atomic(proof / "packing.json", dict(results, release=acc["release"], units=counts, inventory=release["inventory"]))
    monitor = validate(root, tok)
    assert monitor["reference"] == release["monitor"]
    atomic(proof / "monitor.json", monitor)
    print(counts, results["range"], monitor)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
