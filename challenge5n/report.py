"""Recompute the public challenge audit from pinned, complete captures. Never authorize training."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from benchmark_v2.access import tokenizer

from .cross import cross
from .failure import mutate, resume, rows, semantic
from .isolation import attempts, lifecycle
from .probes import precision, probe, require
from .reproduce import ROOT, SCORE, pinned


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def validate(root, mode, summary):
    # Rebuild the 5M digest directly from bytes, without calling its log verifier.
    info = summary[mode]
    d = root / mode
    files = sorted((d / "responses").iterdir())
    require([f.name for f in files] == [f"{i:03}.json" for i in range(320)], "Discontinuous responses")
    require(read(d / "identity.json") == info["identity"], "Identity drift")
    require(read(d / "complete.json") == info["completion"], "Completion sidecar drift")
    h = sha256((d / "identity.json").read_bytes())
    for f in files:
        require(f.is_file() and not f.is_symlink(), "Unexpected file")
        h.update(f.name.encode())
        h.update(f.read_bytes())
    require(h.hexdigest() == info["completion"]["log"], "Response digest drift")
    return [semantic(r) for r in rows(d)]


def audit(folder, old, tok_path, summary_pin):
    source = pinned()
    fresh = folder / "repeat"
    require(digest(fresh / "summary.json") == summary_pin and digest(old / "summary.json") == SCORE, "Wrong aggregate")
    repeated = read(fresh / "summary.json")
    require(repeated["shortcuts"] == source["shortcuts"], "Shortcut score drift")
    for mode in ("reference", "initial"):
        original = validate(old, mode, source)
        rerun = validate(fresh, mode, repeated)
        require(original == rerun and len({r["key"] for r in original}) == 320, "Non-timing drift")
        for key in ("identity", "audit", "free", "diagnostic"):
            require(repeated[mode][key] == source[mode][key], "Measure drift")
    require(digest(fresh / "review.md") == digest(old / "review.md"), "Displayed evidence drift")
    require((fresh / "aggregate.log").read_bytes() == (fresh / "noop.log").read_bytes(), "Replay drift")
    require(summary_pin in (fresh / "noop.log").read_text(), "Unverified summary")
    markdown = (fresh / "review.md").read_text(encoding="utf8")
    tok = tokenizer(tok_path)
    text = probe(markdown, tok)
    scope = attempts(tok)
    stats = read(folder / "screen.json")
    findings = read(folder / "structure.json")
    require(
        stats["flags"] == findings["verified_unique_texts"] and findings["remaining_flags"] == 0, "Unreviewed flags"
    )
    for k in ("flags", "screen", "structure"):
        require(read(folder / (k + ".json")) == read(folder / "rescan" / (k + ".json")), "Exposure drift")
    inputs = [
        "flags.json",
        "structure.json",
        "screen.json",
        "repeat/review.md",
        "repeat/seconds.json",
        "repeat/noop.log",
        "repeat/reference/complete.json",
        "repeat/initial/complete.json",
    ]
    return dict(
        schema="public-5n.1",
        scope="5M rehearsal only",
        phase6="hold",
        release_authority=False,
        independent_reviewer=False,
        optimizer_steps=0,
        training_authorized=False,
        private_generation=False,
        disposition="revise_before_expansion",
        submission="c4298ee105449b490979f009aeba4e4ec90fe1dc",
        original_sha256=SCORE,
        repeat_sha256=summary_pin,
        code={f.name: digest(f) for f in sorted((ROOT / "challenge5n").glob("*.py"))},
        evidence={f: digest(folder / f) for f in inputs},
        recording=dict(
            identical_rows_except_time_per_engine=320,
            log_sha256={m: repeated[m]["completion"]["log"] for m in ("reference", "initial")},
            elapsed_seconds=read(fresh / "seconds.json"),
            cost=repeated["initial"]["cost"],
            device=repeated["initial"]["completion"],
            checkpoint=repeated["initial"]["identity"]["checkpoint"],
            reference_correct=source["reference"]["free"]["overall"]["correct"],
            initial_correct=repeated["initial"]["free"]["overall"]["correct"],
            ranking=repeated["initial"]["diagnostic"],
        ),
        public_text=text,
        crossed_wording=cross(markdown),
        access=scope,
        filters=lifecycle(tok),
        exposure=stats,
        roles=findings,
        mutations=mutate(),
        resume=resume(fresh, tok_path),
        precision=precision(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "old", "tokenizer"):
        p.add_argument(k, type=Path)
    p.add_argument("summary_sha256")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    value = audit(args.folder, args.old, args.tokenizer, args.summary_sha256)
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    output = args.folder / "audit.json"
    if args.write:
        with output.open("xb") as file:
            file.write(data)
    require(output.read_bytes() == data, "Changed 5N audit")
    print(value["disposition"], digest(output))
