"""Offline source-review preflight. No source extraction, release construction or approval."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.data.forward_replay import ORIGIN, QUARANTINED_GROUPS, filtered, verify_units
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import digest

REQUEST = "43d7712f1d7615fd9b86c9e51d03441afe8f99c2163c45b6b969524305dc5c48"


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def check_request(rows, request):
    expected = [{k: row[k] for k in ("suite", "original", "chain", "family", "split", "sha256", "n")} for row in rows]
    if (
        request["revision"] != ORIGIN
        or request["required_field"] != "word_prediction_corpus"
        or request["groups"] != expected
    ):
        raise ValueError("Original-unit request does not match the quarantined groups")
    counts = Counter()
    distinct = set()
    for row in expected:
        for number in row["original"]:
            key = row["suite"], number
            if key in distinct:
                raise ValueError("Repeated unit ID")
            distinct.add(key)
            counts[row["suite"], row["split"]] += 1
    return {s: {k: counts[s, k] for k in ("train", "validation")} for s in sorted({s for s, _ in counts})}


def preflight(ancestor, request_path, inventory=None, pin=None):
    if (inventory is None) != (pin is None):
        raise ValueError("Provide both the independent inventory and its separately obtained SHA-256")
    data = request_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != REQUEST:
        raise ValueError("Request hash mismatch")
    source = ancestor / "index/tokenizer.json"
    if sha(source) != TOKENIZER:
        raise ValueError("Tokenizer hash mismatch")
    tok = DevelopmentalTokenizer.load(source)
    rows = filtered(ancestor / "replay/forward.json", tok)
    if digest(rows) != QUARANTINED_GROUPS:
        raise ValueError("Quarantined group hash mismatch")
    counts = check_request(rows, json.loads(data, object_pairs_hook=unique_object))
    result = dict(
        request_sha256=REQUEST,
        source_revision=ORIGIN,
        counts=counts,
        groups=len(rows),
        original_units=sum(sum(x.values()) for x in counts.values()),
        status="awaiting independent inventory",
        release_created=False,
    )
    if inventory is not None:
        raw = inventory.read_bytes()
        if not pin or hashlib.sha256(raw).hexdigest() != pin.lower():
            raise ValueError("Independent inventory hash mismatch")
        obj = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(obj, dict) or not isinstance(obj.get("units"), list):
            raise ValueError("Expected an independent unit inventory")
        if any(
            not isinstance(v, dict) or type(v.get("n")) is not int or not isinstance(v.get("text"), str)
            for v in obj["units"]
        ):
            raise ValueError("Malformed source unit")
        verify_units(rows, tok, raw, pin.lower())
        result.update(status="inventory consistent with request", inventory_sha256=pin.lower())
    return result


if __name__ == "__main__":
    if sys.modules.get("entailment_lab", False) is not None:
        raise SystemExit("Use the Phase 5I isolation hook")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ancestor", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--inventory-sha256")
    args = parser.parse_args()
    try:
        result = preflight(args.ancestor, args.request, args.inventory, args.inventory_sha256)
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        raise SystemExit(f"Source preflight failed: {exc}") from exc
    print(json.dumps(result, indent=2))
    if args.inventory is None:
        raise SystemExit(2)
