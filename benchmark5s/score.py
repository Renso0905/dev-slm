"""Score recorded free replies. Retrieval support is reconstructed separately from log contents."""

import json
import math
from collections import Counter
from functools import lru_cache

from benchmark5o.forms import SIX, choices, worlds
from benchmark5o.language import reference
from benchmark5o.reader import read
from benchmark5o.score import evaluate
from benchmark_v2.record import history
from benchmark_v2.score import cost, mark, summarize
from challenge5n.probes import require

from .capture import identity, prefix, signature
from .linked import LinkedLibrary
from .panel import assignment, prompt, show

NO_PROOF = ("no_source", "scope", "decoy")
SIGNALS = tuple("signal_" + k for k in "abcd")
FIXED = "fixed_library"


def adjudicate(t, raw, status, support):
    # Only negative controls may lack a support requirement. Never infer eligibility from a reply.
    if t.variant in NO_PROOF:
        require(support is None, "Bad negative control")
    else:
        require(type(support) is bool, "Missing support audit")
        if t.access != "fixed_library":
            require(support, "Invalid supplied or local evidence")
    return mark(t, raw, support, status)


@lru_cache
def ordered():
    return tuple(t for t, _ in assignment())


def scores(marks):
    require(len(marks) == 436 and tuple(m.trial for m in marks) == ordered(), "Missing, swapped or duplicate turn")
    for m in marks:
        if m.trial.variant in NO_PROOF:
            require(m.supported is None, "Negative control support")
        else:
            require(type(m.supported) is bool and (m.trial.access == FIXED or m.supported), "Invalid support")
    original = evaluate(marks[:404])
    by = {m.trial.key: m for m in marks}
    require(len(by) == 436, "Duplicate key")
    metrics = Counter()
    for w in worlds():

        def ok(v):
            return by[f"{w.number:02}/fixed_library/{v}"].qualified

        metrics["signals_and_anchor"] += int(ok("search") and all(ok(v) for v in SIGNALS))
        metrics["all_turns"] += int(all(m.qualified for m in marks if m.trial.world.number == w.number))
    answerable = [m for m in marks if m.trial.variant not in (*NO_PROOF, "missing", "conflict")]
    abstain = sum(m.answer in ("unknown", "conflict") or m.answer.startswith("need ") for m in answerable)
    require(len(answerable) == 356, "Wrong abstention denominator")
    return dict(
        core=original["core"],
        matched=original["matched_correct"],
        **metrics,
        free=summarize(marks),
        qualified=sum(m.qualified for m in marks),
        unsupported=sum(m.supported is False for m in marks),
        correct_without_support=sum(m.correct and m.supported is False for m in marks),
        invalid=sum(m.answer == "invalid" for m in marks),
        timeouts=sum(m.answer == "timeout" for m in marks),
        false_abstentions=[abstain, len(answerable)],
        signals=summarize([m for m in marks if m.trial.variant in SIGNALS]),
        public_intervals=None,
    )


def verify(folder, mode, pin, tok):
    done = json.loads((folder / "complete.json").read_bytes())
    rows = prefix(folder, identity(mode), pin)
    require(
        len(rows) == done["count"] == 436 and done["unchanged"] is True and done["steps"] == 0 and done["log"] == pin,
        "Incomplete response record",
    )
    marks = []
    entries = []
    ranks = Counter()
    for i, ((t, lights), row) in enumerate(zip(assignment(), rows, strict=True)):
        with LinkedLibrary(tok, prompt(t)) as lib:
            d, r = show(t, lights, tok, lib, history(t, rows[i - 1] if i else None))
            require(all(row[k] == v for k, v in signature(d, r).items()), "Changed evidence or candidate trace")
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ("seconds", "diagnostic_seconds")), "Invalid time")
        require(
            len(row["route_weights"]) <= 16
            and all(
                len(route) == 3 and all(math.isfinite(x) and 0 <= x <= 1 for x in route) and abs(sum(route) - 1) < 1e-4
                for route in row["route_weights"]
            ),
            "Bad router trace",
        )
        if d.supported is not False:
            require(reference(d.view) == read(d.view.prompt, d.view.records) == t.expected, "Oracle disagreement")
        if mode == "reference":
            require(row["status"] == "ok" and row["raw"] == reference(d.view), "Script drift")
        m = adjudicate(t, row["raw"], row["status"], d.supported)
        if mode == "initial" and t.variant in SIX:
            rank = row["ranked"]
            require((rank in (*choices(t.world), "tie")) if row["status"] == "ok" else rank is None, "Bad diagnostic")
            ranks["scheduled"] += 1
            ranks["correct"] += int(rank == t.expected)
            ranks["ties"] += int(rank == "tie")
        else:
            require(row["ranked"] is None, "Unscheduled diagnostic")
        entries.append((t, d))
        marks.append(m)
    return (
        dict(
            log=pin,
            completion=done,
            cost=cost(rows),
            scores=scores(marks),
            ranked=dict(ranks),
            max_prompt=max(r["ids"] for r in rows),
            max_calls=max(r["calls"] for r in rows),
            max_pool=max(r["pool"] for r in rows),
        ),
        entries,
        marks,
    )
