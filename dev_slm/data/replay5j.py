"""Build a non-launchable review corpus from complete, source-matched forward groups."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from dev_slm.data.development_sources import normalize, sha
from dev_slm.data.forward_replay import ORIGIN, check_text, pack, replay_slots, text_hash, validate_groups
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import digest

REVIEW = "unified-corpus-v11-review"
PARENT = "e5063cfcf811c284c6c11fa0ec1eff78849c4e13f33e59a0b982be65c2d61c52"
REQUEST = "43d7712f1d7615fd9b86c9e51d03441afe8f99c2163c45b6b969524305dc5c48"
TRACE = "62f557cf5067f3cfd92ed9f01e2524281858afbf0c5e53ae380fa2902657d452"
PROJECTION = "22b723e85bad152b1ce3ab9006e299a8759a7b02290f4a65413f9230b0bcff9c"
SUBSET = "9cb49248b7511bbe3144dd30797710e0bcc47dc857a0ae365c8f7780ce0a586d"
GROUPS = "b8c06b1f0f517b9bc1e50b78f98cd725f5c94c60c425e2da7c36fa1d91dcf5be"
SCHEDULE = "3fc84bb8720e2486444eee0e69a9364c0e4dd48b94118ebffc69da856100c613"
ALIASES = {402: 65}  # ID 395 is already excluded with its incomplete group.


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Wrong input digest for {path.name}")
    return json.loads(raw)


def encode(group, tok):
    text = " ".join(v["text"].strip() for v in group)
    ids = tok.encode(text)
    return dict(
        **{k: group[0][k] for k in ("suite", "family", "chain", "split")},
        original=[v["id"] for v in group],
        text=text,
        ids=ids,
        n=len(ids),
        sha256=text_hash(text),
    )


def selected(request, trace, projection, tok):
    if (
        projection["revision"] != ORIGIN
        or projection["training_authorized"] is not False
        or projection["field"] != "word_prediction_corpus"
    ):
        raise ValueError("Unexpected audit source")
    direct = {(v["suite"], v["id"]): v for v in projection["records"]}
    evidence = {(v["suite"], v["id"]): v for v in trace["units"]}
    kept = []
    aliases = {}
    for i, (g, t) in enumerate(zip(request["groups"], trace["groups"], strict=True)):
        if t["group"] != i or any(t[k] != g[k] for k in ("original", "suite", "split")):
            raise ValueError("Wrong group trace")
        if t["result"] != "matched":
            continue
        members = []
        for number in g["original"]:
            key = g["suite"], number
            v, e = direct[key], evidence[key]
            if (
                e["result"] != "direct"
                or e["group"] != i
                or e["group_result"] != "matched"
                or any(v[k] != g[k] for k in ("family", "chain", "split"))
                or e["sha256"] != v["sha256"]
                or e["n"] != v["n"]
            ):
                raise ValueError("Unverified original unit")
            check_text(v["suite"], v["chain"], v["text"])
            if text_hash(v["text"]) != v["sha256"] or len(tok.encode(v["text"])) != v["n"]:
                raise ValueError("Unit hash or token mismatch")
            members.append(v)
        row = encode(members, tok)
        if any(row[k] != g[k] for k in g):
            raise ValueError("Group reconstruction mismatch")
        for v in members:
            if v["suite"] == "lrffc" and v["id"] in ALIASES:
                other = direct["lrffc", ALIASES[v["id"]]]
                if (
                    normalize(v["text"]) != normalize(other["text"])
                    or tok.encode(v["text"]) != tok.encode(other["text"])
                    or v["split"] != other["split"]
                ):
                    raise ValueError("Unexpected alias")
                aliases[v["id"]] = other["id"]
                continue
            split = "validation" if v["family"] == "intraverbal-6" else v["split"]
            kept.append(dict(v, group=i, split=split))
    if aliases != ALIASES or len(kept) != 1049:
        raise ValueError("Incomplete matched subset")
    return dict(
        schema="forward-review-only-v1",
        revision=ORIGIN,
        training_authorized=False,
        request=REQUEST,
        trace=TRACE,
        projection=PROJECTION,
        lrffc_aliases={str(k): v for k, v in aliases.items()},
        units=kept,
    )


def reconstruct(data, tok):
    groups = {}
    texts, tokens = set(), set()
    totals, reserved = Counter(), Counter()
    for v in data["units"]:
        suite, text = v["suite"], v["text"]
        ids = tuple(tok.encode(text))
        check_text(suite, v["chain"], text)
        if normalize(text) in texts or ids in tokens or text_hash(text) != v["sha256"] or len(ids) != v["n"]:
            raise ValueError("Duplicate or changed unit")
        texts.add(normalize(text))
        tokens.add(ids)
        group = groups.setdefault(v["group"], [])
        if group and any(group[0][k] != v[k] for k in ("suite", "family", "chain", "split")):
            raise ValueError("Mixed group")
        group.append(v)
        totals[suite] += 1
        reserved[suite] += v["split"] == "validation"
    rows = [encode(g, tok) for g in groups.values()]
    validate_groups(rows, tok)
    if any(50 * reserved[k] < n for k, n in totals.items()):
        raise ValueError("Insufficient unit reservation")
    return rows


def inputs(request, audit, tok):
    return selected(
        pinned(request, REQUEST),
        pinned(audit / "trace.json", TRACE),
        pinned(audit / "projection.json", PROJECTION),
        tok,
    )


def artifacts(data, tok, slots):
    if digest(data) != SUBSET:
        raise ValueError("Wrong review subset")
    rows = reconstruct(data, tok)
    plan, report = pack(rows, slots)
    if report["groups"] != GROUPS or report["schedule"] != SCHEDULE:
        raise ValueError("Review plan changed")
    return dict(forward=rows, schedule=plan, exposure=report)


def verify_review(root, tok, pin):
    folder = root / "replay"
    data = pinned(folder / "units.json", pin)
    expected = artifacts(data, tok, replay_slots(root))
    for name, value in expected.items():
        if digest(json.loads((folder / f"{name}.json").read_bytes())) != digest(value):
            raise ValueError(f"Review replay drift: {name}")
    return expected["exposure"]


def inherited(files):
    fixed = {
        name: pin
        for name, pin in files.items()
        if not name.startswith("replay/") and name not in ("audit/confirmation-final.json", "audit/cross.json")
    }
    if digest(fixed) != "c0cc4d7f2ffebc05b67cb28ed1eb0fe22ae79bf358f2b3924f46cedf9dac6945":
        raise ValueError("Unexpected non-replay change")
    return fixed


def inherit(parent, root):
    release = pinned(parent / "manifest.json", PARENT)
    root.mkdir()
    for name, pin in inherited(release["files"]).items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, target)
        if sha(target) != pin:
            raise ValueError(f"Changed parent file: {name}")


def build(parent, root, request, audit, proof):
    inherit(parent, root)
    tok = DevelopmentalTokenizer.load(root / "index/tokenizer.json")
    data = inputs(request, audit, tok)
    folder = root / "replay"
    folder.mkdir()
    for name, value in dict(units=data, **artifacts(data, tok, replay_slots(root))).items():
        (folder / f"{name}.json").write_bytes(json.dumps(value, sort_keys=True).encode())
    proof.mkdir(exist_ok=True, parents=True)
    inventory = sha(folder / "units.json")
    request_data = dict(
        revision=ORIGIN,
        required_field="word_prediction_corpus",
        purpose="independent verification only",
        candidate_inventory=inventory,
        units=[{k: v for k, v in row.items() if k != "text"} for row in data["units"]],
    )
    with (proof / "unit_request.json").open("x", encoding="utf8") as f:
        json.dump(request_data, f, indent=2)
    print(inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("parent", "root", "request", "audit", "proof"):
        parser.add_argument(field, type=Path)
    build(**vars(parser.parse_args()))
