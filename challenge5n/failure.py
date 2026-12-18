"""Exercise scoring and recovery against throwaway state. Never mutate the input captures."""

import json
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_v2.forms import panel
from benchmark_v2.record import encode, identity, log_hash, read_prefix, run
from benchmark_v2.score import mark, results

from .probes import require


def reject(fn):
    try:
        fn()
    except (ValueError, FileNotFoundError):
        return
    raise ValueError("Mutation escaped validation")


def rows(path):
    return [json.loads(f.read_bytes()) for f in sorted((path / "responses").glob("*.json"))]


def semantic(row):
    return {k: v for k, v in row.items() if k not in ("seconds", "diagnostic_seconds")}


def resume(root, token_path):
    ref = root / "reference"
    meta = identity("reference", "cpu")
    original = rows(ref)
    cut = next(i for i, t in enumerate(panel()) if i > 220 and t.variant == "restored")
    with TemporaryDirectory(dir=root.parent) as temp:
        path = Path(temp)
        folder = path / "responses"
        folder.mkdir()
        shutil.copyfile(ref / "identity.json", path / "identity.json")
        for i in range(cut):
            shutil.copyfile(ref / "responses" / f"{i:03}.json", folder / f"{i:03}.json")
        pin = log_hash(path)
        require(read_prefix(path, meta, pin) == original[:cut], "Incorrect prefix")
        reject(lambda: read_prefix(path, meta, None))
        reject(lambda: read_prefix(path, meta | {"device": "cuda"}, pin))
        file = folder / "000.json"
        file.write_bytes(encode(original[0] | {"raw": "tampered"}))
        reject(lambda: read_prefix(path, meta, pin))
        file.write_bytes(encode(original[1]))
        reject(lambda: read_prefix(path, meta, log_hash(path)))
        file.write_bytes(encode(original[0]))
        extra = folder / "999.json"
        extra.write_bytes(encode(original[0]))
        reject(lambda: read_prefix(path, meta, log_hash(path)))
        extra.unlink()
        run(token_path, path, resume=pin)
        fresh = rows(path)
        require(list(map(semantic, fresh)) == list(map(semantic, original)), "Resume changes evidence")
        reject(lambda: run(token_path, path, resume=log_hash(path)))
        return dict(
            prefix=cut,
            matched=len(fresh),
            rejected=["unpinned", "different_device", "edited_text", "duplicate", "noncontiguous", "already_complete"],
        )


def mutate():
    turns = panel()
    marks = [mark(t, t.expected, None if t.variant in ("no_source", "decoy", "scope") else True) for t in turns]
    require(results(marks)["completions"]["all_twenty"] == 16, "Inconsistent perfect control")
    reject(lambda: results(marks[:-1]))
    reject(lambda: results(marks[:-1] + [marks[0]]))
    changes = {}

    def change(name, variant, fn):
        edited = [fn(m) if m.trial.access == "fixed_library" and m.trial.variant == variant else m for m in marks]
        s = results(edited)
        require(s["overall"]["attempted"] == 320 and s["completions"]["all_twenty"] == 0, "Wrong failure denominator")
        changes[name] = dict(
            correct=s["overall"]["correct"], primary=s["primary"], repair=s["completions"]["repair_both"]
        )

    change("unsupported", "search", lambda m: replace(m, supported=False))
    change("timeout", "goal", lambda m: mark(m.trial, m.trial.expected, True, "timeout"))
    change("ambiguous", "fact", lambda m: mark(m.trial, m.trial.expected + " or unknown", True))
    for kind in ("missing", "conflict", "restored"):
        change(kind, kind, lambda m: mark(m.trial, "unknown", True))
    require(changes["unsupported"] == dict(correct=320, primary=0, repair=16), "Unsupported guess rescued")
    require(all(changes[k]["correct"] == 304 for k in changes if k != "unsupported"), "Incorrect mutation score")
    require(changes["missing"]["repair"] == changes["restored"]["repair"] == 0, "Half repair counted")
    return changes
