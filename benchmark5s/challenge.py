"""Run the public instrument checks independently of frozen learner answers."""

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark5o import audit
from benchmark5o.forms import SIX, trial, worlds
from benchmark5o.reader import parse_view
from benchmark_v2.access import tokenizer
from benchmark_v2.record import encode, log_hash
from challenge5n.probes import by_header, require
from dev_slm.memory.library import Record, Scope

from .capture import identity, prefix, run
from .linked import LinkedLibrary
from .panel import assignment, prompt, show
from .score import adjudicate, scores, verify
from .search import WorkingLibrary


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("Invalid input accepted")


def boundaries(tok, cls):
    a = Scope("demo", session="visitor", time=4)
    entry = Record("book", "source", "semantic", "River boating. April Janet visits Hill.", "press", version=2)
    other = replace(entry, key="other", version=1, text="River boating. April Janet visits Dale.")
    q = "River. Where is Janet?"
    request = f"Sections: boating.\n{q}\nReply:"
    checked = []
    for label, scope, record in (
        ("world", replace(a, world="elsewhere"), other),
        ("edition", replace(a, edition=2), other),
        ("session", replace(a, session="guest"), other),
        ("split", replace(a, split="train"), other),
        ("grant", a, replace(other, access="staff")),
        ("future", a, replace(other, start=5)),
        ("expired", a, replace(other, until=4)),
        ("obsolete", a, replace(other, key="source")),
    ):
        with cls(tok, request) as mgr:
            mgr.publish(a, [entry])
            before = mgr.read(a, q)
            mgr.publish(scope, [record])
            after = mgr.read(a, q)
            require(
                len(after.hits) == 1 and before.hits == after.hits and before.searches == after.searches, "Scope leak"
            )
            mgr.pack(after)
            reject(lambda: mgr.pack(before))
            reject(lambda: mgr.pack(replace(after, scope=replace(a, session="another"))))
            reject(lambda: mgr.pack(replace(after, hits=(replace(after.hits[0], ids=(40,)),))))
            if label in ("grant", "future", "expired"):
                permitted = {
                    "grant": replace(a, grants=("public", "staff")),
                    "future": replace(a, time=5),
                    "expired": replace(a, time=3),
                }[label]
                require(len(mgr.read(permitted, q).hits) == 2, "Valid evidence lost")
            checked.append(label)
    return checked


def inspect(t, tok):
    with LinkedLibrary(tok, prompt(t)) as manager:
        return show(t, (), tok, manager)


def controls(entries, tok):
    report = audit.verify(entries[:404], tok)
    for a in ("fixed_library", "supplied"):
        headers = [
            (t, by_header(parse_view(d.view.prompt, d.view.records)[0]))
            for t, d in entries
            if t.access == a and t.variant in SIX
        ]
        require(len(headers) == 96, "Header control")
        total = sum(all(reply == t.expected for t, reply in headers if t.world.number == i) for i in range(16))
        report["shortcuts"].setdefault("headers_only", {})[a] = total
    require(
        len(report["shortcuts"]) == 14
        and all(v["fixed_library"] == v["supplied"] == 0 for v in report["shortcuts"].values()),
        "Shortcut completed a family",
    )
    require(
        report["metadata_matched_pairs"] == 64
        and report["header_only_pair_pass"] == 0
        and report["perspective_triples"] == 4
        and report["opposite_completions"] == 480
        and report["orientation_checks"] == 1152
        and report["position_pass_role_cross"] == 0,
        "Challenge drift",
    )
    return report


def interventions(tok, marks):
    changed = {}
    deletion_count = 0
    for w in worlds():
        t = trial(w, "fixed_library", "search")
        base, r = inspect(t, tok)
        rev, revread = inspect(replace(t, cards=t.cards[::-1]), tok)
        require(rev == base and r.searches == revread.searches, "Order sensitivity")
        require(
            inspect(trial(w, "fixed_library", "scope"), tok)[0] == inspect(trial(w, "fixed_library", "decoy"), tok)[0],
            "Scope side channel",
        )
        for card in t.cards:
            if card.uid in t.required:
                d, _ = inspect(replace(t, cards=tuple(x for x in t.cards if x != card)), tok)
                require(d.supported is False, "Missing evidence credited")
                deletion_count += 1
                changed[t.key] = adjudicate(t, t.expected, "ok", d.supported)
    replay = scores([changed.get(m.trial.key, m) for m in marks])
    require(
        replay["core"]["primary"] == 0
        and replay["core"]["completions"]["fixed_library_raw"] == 16
        and replay["correct_without_support"] == 16
        and replay["free"]["attempted"] == 436,
        "Denominator leak",
    )
    reject(lambda: scores(marks[:-1]))
    reject(lambda: scores(marks[:-1] + marks[:1]))
    outcomes = {}
    for variant in ("goal", "fact", "conflict", "signal_c", "restored", "reality"):
        altered = []
        for m in marks:
            t = m.trial
            if t.variant == variant and t.access == "fixed_library":
                m = adjudicate(t, "invalid response", "timeout" if variant == "goal" else "ok", m.supported)
            altered.append(m)
        result = scores(altered)
        key = (
            result["core"]["primary"]
            if variant in ("fact", "goal")
            else (
                result["signals_and_anchor"]
                if variant == "signal_c"
                else result["matched"]["heard_vs_actual"]
                if variant == "reality"
                else result["matched"]["all_information_checks"]
            )
        )
        require(key == 0 and result["free"]["attempted"] == 436, "Partial answer rescued")
        outcomes[variant] = result["invalid"] + result["timeouts"]
    return dict(
        deletions=deletion_count,
        unsupported_raw_correct=replay["correct_without_support"],
        unsupported_primary=replay["core"]["primary"],
        scope_pairs=16,
        reversed_catalogs=16,
        negative_mutations=outcomes,
    )


def restart(root, tok_path, pin):
    original = root / "reference"
    meta = identity("reference")
    rows = prefix(original, meta, pin)
    cut = max(i for i, (t, _) in enumerate(assignment()) if t.variant == "restored")
    with TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)
        (path / "responses").mkdir()
        shutil.copyfile(original / "identity.json", path / "identity.json")
        for n in range(cut):
            key = f"responses/{n:03}.json"
            shutil.copyfile(original / key, path / key)
        trusted = log_hash(path)
        require(prefix(path, meta, trusted) == rows[:cut], "Prefix drift")
        first = path / "responses/000.json"
        first.write_bytes(encode(rows[0] | dict(raw="changed")))
        reject(lambda: prefix(path, meta, trusted))
        first.write_bytes(encode(rows[1]))
        reject(lambda: prefix(path, meta, log_hash(path)))
        first.write_bytes(encode(rows[0]))
        run(tok_path, path, resume=trusted)
        resumed = prefix(path, meta, log_hash(path))

        def semantic(r):
            return {k: v for k, v in r.items() if k not in ("seconds", "diagnostic_seconds")}

        require(len(resumed) == 436 and list(map(semantic, resumed)) == list(map(semantic, rows)), "Recovery drift")
    return cut


def challenge(root, tok_path, pin):
    tok = tokenizer(tok_path)
    summary, entries, marks = verify(root / "reference", "reference", pin, tok)
    require(summary["scores"]["qualified"] == 436, "Incomplete public reference")
    return dict(
        reference=summary,
        audit=controls(entries, tok),
        mutations=interventions(tok, marks),
        filters={cls.__name__: boundaries(tok, cls) for cls in (WorkingLibrary, LinkedLibrary)},
        resume_after=restart(root, tok_path, pin),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    result = challenge(args.root, args.tokenizer, args.pin)
    with (args.root / "challenge.json").open("x") as out:
        json.dump(result, out, sort_keys=True)
    print(result["mutations"])
