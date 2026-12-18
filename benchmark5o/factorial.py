"""Complete the public two-light factorial without replacing or reselecting any captured answers."""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch

from benchmark_v2.access import tokenizer
from benchmark_v2.record import INITIAL, ROOT, TENSORS, digest, encode, fingerprint, frozen, sha, sync
from challenge5n.probes import require

from .access import ScopedLibrary, deliver
from .forms import choices, signals, trial, worlds
from .language import reference
from .reader import read
from .record import identity


def extra():
    for w in worlds():
        seen = {signals(w, k) for k in ("signal_a", "signal_b")}
        require(len(seen) == 2, "Invalid signal pair")
        rest = [x for x in product(("Sun", "Red"), repeat=2) if x not in seen]
        for suffix, lamps in zip(("signal_c", "signal_d"), rest, strict=True):
            b = trial(w, "fixed_library", "search")
            expected = b.expected if lamps[0] == lamps[1] else next(x for x in choices(w) if x != b.expected)
            yield replace(b, variant=suffix, expected=expected), lamps


def display(t, lamps, tok, manager):
    d, selection = deliver(t, tok, manager)
    v = replace(d.view, lamps=lamps)
    n = len(tok.encode(v.prompt))
    require(
        n <= 1004 and d.supported and reference(v) == read(v.prompt, v.records) == t.expected,
        "Incomplete signal intervention",
    )
    return replace(d, view=v, prompt_ids=n), selection


def binding(root):
    return dict(
        source=sha(ROOT / "benchmark5o/factorial.py"),
        core=identity("initial", "cuda"),
        captures={k: sha(root / k / "complete.json") for k in ("reference", "initial")},
        assignment=digest([(t.key, t.expected, lamps) for t, lamps in extra()]),
    )


@torch.inference_mode()
def capture(root, tok, checkpoint):
    meta = binding(root)
    model, adapter = frozen(checkpoint, "cuda")
    reader = adapter(model, tok, loops=8)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = []
    for t, lamps in extra():
        before = time.perf_counter()
        with ScopedLibrary(tok) as manager:
            d, selection = display(t, lamps, tok, manager)
            raw, trace = reader.respond(d.view.prompt, manager, selection, max_ids=16)
            sync("cuda")
            rows.append(
                dict(
                    key=t.key,
                    delivery=digest(asdict(d)),
                    raw=raw,
                    status="ok",
                    ranked=None,
                    reference=reference(d.view),
                    route_weights=[list(x["route_probabilities"]) for x in trace],
                    seconds=time.perf_counter() - before,
                    diagnostic_seconds=0,
                    ids=d.prompt_ids,
                    pool=d.tokens,
                    calls=d.calls,
                    visible=list(d.visible),
                )
            )
    require(
        binding(root) == meta
        and sha(checkpoint) == INITIAL
        and fingerprint(model) == TENSORS
        and not any(p.grad is not None or p.requires_grad for p in model.parameters()),
        "Frozen boundary violated",
    )
    return dict(
        meta=meta,
        rows=rows,
        steps=0,
        unchanged=True,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        elapsed=time.perf_counter() - start,
    )


def verify(root, tok, pin):
    raw = (root / "factorial.json").read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed supplement")
    data = json.loads(raw)
    require(data["meta"] == binding(root) and data["steps"] == 0 and data["unchanged"], "Wrong supplement")
    entries = []
    for (t, lamps), row in zip(extra(), data["rows"], strict=True):
        with ScopedLibrary(tok) as manager:
            d, _ = display(t, lamps, tok, manager)
        require(
            row["key"] == t.key
            and row["delivery"] == digest(asdict(d))
            and row["status"] == "ok"
            and row["ranked"] is None
            and row["reference"] == t.expected
            and (row["ids"], row["pool"], row["calls"], row["visible"])
            == (d.prompt_ids, d.tokens, d.calls, list(d.visible))
            and math.isfinite(row["seconds"])
            and row["seconds"] >= 0
            and len(row["route_weights"]) <= 16,
            "Supplement mismatch",
        )
        entries.append((t, d))
    return entries, data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "tokenizer", "checkpoint"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    f = args.root / "factorial.json"
    if f.exists():
        raise FileExistsError(f)
    result = capture(args.root, tokenizer(args.tokenizer), args.checkpoint)
    with f.open("xb") as stream:
        stream.write(encode(result))
    print(len(result["rows"]), sha(f), result["elapsed"], result["peak_mib"])
