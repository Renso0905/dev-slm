"""Final V2 public search and scoring entry point. No training or private assignment interface."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from benchmark5o.forms import SIX, period, worlds
from benchmark_v2.access import tokenizer
from benchmark_v2.forms import Card
from benchmark_v2.record import ROOT, digest, history, sha
from challenge5n.probes import require
from protocol5p.pressure import make_case
from protocol5p.query import CROWDED

from .capture import PIN, identity, prefix, spec
from .linked import LinkedLibrary
from .panel import assignment, prompt, show
from .pressure import ORIGINAL, row
from .score import adjudicate, scores, verify
from .search import WorkingLibrary

FINAL = ROOT / "configs/phase5s_final.json"


def contract():
    cfg = spec()
    settings = json.loads(FINAL.read_bytes())
    require(
        settings["base_sha256"] == PIN
        and settings["policy"] == "subject_linked_v1"
        and all(sha(ROOT / k) == value for k, value in settings["pins"].items())
        and settings["phase6"] == "hold"
        and settings["training_authorized"] is False
        and settings["private_generation"] is False,
        "Changed final policy",
    )
    return cfg, settings


def execute(tok, respond):
    """Pass only the rendered prompt and ordered text to an external text reader. Recreate scope per turn."""
    contract()
    marks = []
    rows = []
    for t, lamps in assignment():
        with LinkedLibrary(tok, prompt(t)) as mgr:
            d, r = show(t, lamps, tok, mgr, history(t, rows[-1] if rows else None))
            try:
                raw = respond(d.view.prompt, d.view.records)
                status = "ok"
            except TimeoutError:
                raw, status = "", "timeout"
            marks.append(adjudicate(t, raw, status, d.supported))
            rows.append(dict(key=t.key, raw=raw, status=status, trace=digest(r.searches), pool=d.packed_sha256))
    return scores(marks), rows


def recheck(folder, mode, pin, tok):
    """Rescore only after proving identical reader inputs. Changing any input requires fresh capture."""
    contract()
    result, entries, marks = verify(folder, mode, pin, tok)
    rows = prefix(folder, identity(mode), pin)
    traces = []
    for i, ((t, lamps), (trial, original), record) in enumerate(zip(assignment(), entries, rows, strict=True)):
        with WorkingLibrary(tok, prompt(t)) as mgr:
            d, r = show(t, lamps, tok, mgr, history(t, rows[i - 1] if i else None))
            require(t == trial and d == original, "Changed delivery requires new inference")
            traces.append(dict(key=t.key, trace=digest(r.searches), pool=d.packed_sha256))
    return dict(result, equivalent_turns=len(traces), heading_only_trace=digest(traces)), entries, marks


def stress(tok):
    contract()
    records = []
    for name in ORIGINAL:
        for w in worlds():
            for v in ("search",) if name.startswith("neutral") else SIX:
                t = make_case(w, v, "original" if name in CROWDED else name)
                if name in CROWDED:
                    stamp = period(w) + " " if name == "same_month" else ""
                    extra = tuple(
                        Card(f"memo{i}", f"{w.title} {w.fields[i % w.depth]}. {stamp}Staff notice number {i}.")
                        for i in range(12)
                    )
                    t = replace(t, cards=extra + t.cards)
                start = perf_counter()
                with LinkedLibrary(tok, prompt(t)) as mgr:
                    d, r = show(t, (), tok, mgr)
                    stats = row(r, t.required, perf_counter() - start, public=True)
                    require(
                        (stats["reason"] == "complete") == d.supported
                        and all(len(c["candidates"]) <= 8 and c["tokens"] <= 96 for c in r.searches),
                        "Retrieval breach",
                    )
                    records.append(dict(key=t.key, name=name, **stats))
        print(name, len(records), flush=True)
    return dict(policy=sha(FINAL), rows=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = stress(tokenizer(args.tokenizer))
    with args.out.open("x") as out:
        json.dump(result, out, sort_keys=True)
