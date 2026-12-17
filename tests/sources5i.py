"""Source inventory and an original-ID request for the reviewer. No source export or approval."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dev_slm.data.corpus import lines, sha
from dev_slm.data.forward_replay import ORIGIN, filtered
from dev_slm.tokenizer import DevelopmentalTokenizer


def isolation():
    assert sys.modules["entailment_lab"] is None
    try:
        sys.audit("open", "entailment-lab/probe", "r", 0)
    except PermissionError:
        return True
    raise AssertionError("Missing path guard")


def record(root, out):
    assert isolation()
    with ProcessPoolExecutor(1) as pool:
        assert pool.submit(isolation).result()
    manifest = root / "manifest.json"
    assert sha(manifest) == "e5063cfcf811c284c6c11fa0ec1eff78849c4e13f33e59a0b982be65c2d61c52"
    files = json.loads(manifest.read_bytes())["files"]

    def verify(path):
        assert sha(path) == files[path.relative_to(root).as_posix()]

    for name in ("index/documents.jsonl", "index/tokenizer.json", "index/content.bin"):
        verify(root / name)
    archives = {}
    counts = {}
    for catalog in sorted(root.glob("sources/*/release.json")):
        verify(catalog)
        k = catalog.parent.name
        counts[k] = Counter()
        for item in json.loads(catalog.read_bytes()):
            f = root / "sources" / item["path"]
            verify(f)
            assert sha(f) == item["sha256"] and f.stat().st_size == item["size"]
            archives[item["sha256"]] = dict(provider=k, source=item["url"], size=item["size"])
    seen = set()
    owners = {}
    with (out / "source_register.jsonl").open("w", encoding="utf8") as fp:
        for d in lines(root / "index/documents.jsonl"):
            k = d["provider"]
            assert archives[d["dataset"]]["provider"] == k
            key = d["dataset"], d["row"]
            assert key not in seen and owners.setdefault(d["family"], d["split"]) == d["split"]
            seen.add(key)
            counts[k].update([d["split"]])
            counts[k]["tokens"] += d["n"]
            fp.write(
                json.dumps(
                    {
                        key: d[key]
                        for key in (
                            "provider",
                            "dataset",
                            "document",
                            "family",
                            "row",
                            "raw",
                            "clean",
                            "split",
                            "offset",
                            "n",
                        )
                    }
                )
                + "\n"
            )
    for k, c in counts.items():
        result = json.loads((out / f"source-{k}.json").read_bytes())
        assert result == dict(counts=c, issues={})
    rows = filtered(root / "replay/forward.json", DevelopmentalTokenizer.load(root / "index/tokenizer.json"))
    request = dict(
        purpose="request for independent verification only",
        revision=ORIGIN,
        required_field="word_prediction_corpus",
        groups=[{k: r[k] for k in ("suite", "original", "chain", "family", "split", "sha256", "n")} for r in rows],
    )
    (out / "unit_request.json").write_text(json.dumps(request, indent=2))
    result = dict(
        ancestor=sha(manifest),
        isolation=dict(parent=True, spawn=True),
        documents=len(seen),
        counts=counts,
        register=sha(out / "source_register.jsonl"),
        request=sha(out / "unit_request.json"),
        original_units=sum(len(row["original"]) for row in rows),
        archives=archives,
        review="pending",
        training=False,
    )
    (out / "source_summary.json").write_text(json.dumps(result, indent=2))
    print(len(seen), len(archives), result["original_units"])


if __name__ == "__main__":
    record(*map(Path, sys.argv[1:]))
