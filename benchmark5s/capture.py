"""Public-only V2 execution. Frozen, pinned initialization or a scripted plumbing check."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from benchmark5o.forms import SIX, choices
from benchmark5o.language import reference
from benchmark_v2.access import tokenizer
from benchmark_v2.record import (
    INITIAL,
    ROOT,
    TENSORS,
    TOKENIZER,
    digest,
    encode,
    fingerprint,
    frozen,
    history,
    log_hash,
    publish,
    sha,
    sync,
)
from challenge5n.probes import require

from .linked import LinkedLibrary
from .panel import assignment, prompt, show

CONFIG = ROOT / "configs/phase5s.json"
PIN = "2d0d7111cdf9d755ad41f2e8a65ccd1a206822616f6496c464fbe936e1b24adf"


def spec():
    require(sha(CONFIG) == PIN, "Protocol drift")
    cfg = json.loads(CONFIG.read_bytes())
    require(all(sha(ROOT / name) == pin for name, pin in cfg["pins"].items()), "Changed pin")
    return cfg


def identity(mode):
    cfg = spec()
    require(mode in ("initial", "reference"), "Only public reference and initialization allowed")
    code = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted((ROOT / "dev_slm").rglob("*.py"))}
    parent = json.loads((ROOT / "reports/unified_2m_phase5r.json").read_bytes())
    from dev_slm.train.development import digest as package_digest

    require(package_digest(code) == parent["package"] and len(code) == 98, "Frozen package drift")
    files = [
        Path(__file__),
        *(p for name in ("benchmark_v2", "benchmark5o", "challenge5n") for p in (ROOT / name).glob("*.py")),
    ]
    trials = [(asdict(t) | {"required": sorted(t.required)}, lamps) for t, lamps in assignment()]
    return dict(
        schema=cfg["schema"],
        policy=PIN,
        mode=mode,
        package=parent["package"],
        tokenizer=TOKENIZER,
        model=INITIAL if mode == "initial" else None,
        torch=str(torch.__version__),
        assignment=digest(trials),
        engine=digest({p.relative_to(ROOT).as_posix(): sha(p) for p in files}),
        optimizer_steps=0,
        phase6="hold",
    )


def signature(d, selection):
    return dict(
        delivery=digest(asdict(d)),
        trace=digest(selection.searches),
        ids=d.prompt_ids,
        pool=d.tokens,
        calls=d.calls,
        visible=list(d.visible),
    )


def capture(t, lamps, tok, reader, previous, device):
    sync(device)
    start = perf_counter()
    with LinkedLibrary(tok, prompt(t)) as lib:
        d, selection = show(t, lamps, tok, lib, history(t, previous))
        status = "ok"
        routes = []
        try:
            if reader is None:
                raw = reference(d.view)
            else:
                raw, routes = reader.respond(d.view.prompt, lib, selection, max_ids=16)
        except TimeoutError:
            raw, status = "", "timeout"
        sync(device)
        commit = perf_counter()
        rank = None
        if reader is not None and t.variant in SIX and status == "ok":
            options = choices(t.world)
            values = reader.rank(d.view.prompt, lib, selection, options)
            require(len(values) == 2 and all(map(math.isfinite, values)), "Broken ranking")
            rank = "tie" if values[0] == values[1] else options[int(values[1] > values[0])]
        sync(device)
        return dict(
            key=t.key,
            **signature(d, selection),
            raw=raw,
            status=status,
            ranked=rank,
            route_weights=[list(r["route_probabilities"]) for r in routes],
            seconds=commit - start,
            diagnostic_seconds=perf_counter() - commit,
        )


def prefix(folder, meta, pin):
    trials = assignment()
    require(pin and (folder / "identity.json").read_bytes() == encode(meta) and log_hash(folder) == pin, "Log drift")
    paths = sorted((folder / "responses").iterdir())
    require(len(paths) <= len(trials), "Unexpected rows")
    rows = []
    for i, path in enumerate(paths):
        require(path.name == f"{i:03}.json" and path.is_file() and not path.is_symlink(), "Broken prefix")
        row = json.loads(path.read_bytes())
        require(row["key"] == trials[i][0].key, "Assignment mismatch")
        rows.append(row)
    return rows


@torch.inference_mode()
def run(tok_path, out, initial=None, resume=None):
    tok = tokenizer(tok_path)
    device = "cuda" if initial else "cpu"
    meta = identity("initial" if initial else "reference")
    if resume:
        require(not (out / "complete.json").exists(), "Already complete")
        rows = prefix(out, meta, resume)
    else:
        out.mkdir(parents=True)
        (out / "responses").mkdir()
        publish(out / "identity.json", meta)
        rows = []
    reader = None
    if initial:
        model, adapter = frozen(initial, device)
        reader = adapter(model, tok, loops=8)
        torch.cuda.reset_peak_memory_stats()
    turns = assignment()
    start = perf_counter()
    for i in range(len(rows), len(turns)):
        t, lamps = turns[i]
        row = capture(t, lamps, tok, reader, rows[-1] if rows else None, device)
        publish(out / "responses" / f"{i:03}.json", row)
        rows.append(row)
        if (i + 1) % 32 == 0:
            print(i + 1, round(perf_counter() - start, 2), log_hash(out), flush=True)
    if initial:
        require(
            sha(initial) == INITIAL
            and fingerprint(model) == TENSORS
            and not any(p.grad is not None or p.requires_grad for p in model.parameters()),
            "Model changed",
        )
    require(meta == identity(meta["mode"]), "Inputs changed")
    done = dict(
        log=log_hash(out),
        count=len(rows),
        unchanged=True,
        steps=0,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if initial else None,
        device=torch.cuda.get_device_name() if initial else device,
    )
    publish(out / "complete.json", done)
    print(done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--resume")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.tokenizer, args.out, args.initial, args.resume)
