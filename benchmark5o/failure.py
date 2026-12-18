"""Adversarial scoring and recovery checks. All edits target ephemeral copies."""

import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_v2.record import encode, log_hash
from benchmark_v2.score import mark
from challenge5n.failure import reject, rows, semantic
from challenge5n.probes import require

from .forms import panel
from .record import identity, read_prefix, run
from .score import evaluate


def mutations():
    turns = panel()
    marks = [mark(t, t.expected, None if t.variant in ("no_source", "decoy", "scope") else True) for t in turns]
    reject(lambda: evaluate(marks[:-1]))
    reject(lambda: evaluate(marks[:-1] + [marks[0]]))
    outcomes = {}
    for v in ("agreement", "conflict", "missing", "restored", "signal_a", "reality", "goal", "fact", "search"):

        def alter(m):
            if m.trial.variant != v or m.trial.access != "fixed_library":
                return m
            if v == "search":
                return replace(m, supported=False)
            if v == "goal":
                return mark(m.trial, m.trial.expected, True, "timeout")
            return mark(m.trial, m.trial.expected + " or unknown" if v == "fact" else "unknown", True)

        changed = list(map(alter, marks))
        s = evaluate(changed)
        core = s["core"]
        require(core["overall"]["attempted"] == 320, "Denominator loss")
        if v in ("search", "goal", "fact"):
            require(core["primary"] == 0, "Raw or invalid reply rescued")
        elif v in ("agreement", "conflict", "missing", "restored"):
            require(s["matched_correct"]["all_information_checks"] == 0, "False resolution")
        else:
            key = "signal_pair_and_anchor" if v == "signal_a" else "heard_vs_actual"
            require(s["matched_correct"][key] == 0, "Partial response rescued")
        outcomes[v] = dict(
            core_raw=core["overall"]["correct"],
            primary=core["primary"],
            lost_supported=sum(not m.qualified for m in changed),
        )
    return outcomes


def recovery(root, tok_path):
    ref = root / "reference"
    meta = identity("reference", "cpu")
    original = rows(ref)
    cut = next(i for i, t in enumerate(panel()) if i > 275 and t.variant == "restored")
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp)
        folder = path / "responses"
        folder.mkdir()
        shutil.copyfile(ref / "identity.json", path / "identity.json")
        for i in range(cut):
            shutil.copyfile(ref / "responses" / f"{i:03}.json", folder / f"{i:03}.json")
        pin = log_hash(path)
        require(read_prefix(path, meta, pin) == original[:cut], "Wrong prefix")
        reject(lambda: read_prefix(path, meta, None))
        reject(lambda: read_prefix(path, meta | {"version": "5M"}, pin))
        file = folder / "000.json"
        file.write_bytes(encode(original[0] | {"raw": "modified"}))
        reject(lambda: read_prefix(path, meta, pin))
        file.write_bytes(encode(original[1]))
        reject(lambda: read_prefix(path, meta, log_hash(path)))
        file.write_bytes(encode(original[0]))
        extra = folder / "999.json"
        extra.write_bytes(encode(original[0]))
        reject(lambda: read_prefix(path, meta, log_hash(path)))
        extra.unlink()
        run(tok_path, path, resume=pin)
        require(list(map(semantic, rows(path))) == list(map(semantic, original)), "Resume changed recording")
        reject(lambda: run(tok_path, path, resume=log_hash(path)))
        return dict(
            rejected=["no_pin", "wrong_version", "modified", "duplicate", "hole", "completed"],
            prefix=cut,
            matched=len(original),
        )
