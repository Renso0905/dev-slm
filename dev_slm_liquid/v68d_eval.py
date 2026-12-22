"""Score v6.8D forks at common ages and verify the v6.8C controls."""

import argparse
from pathlib import Path
from time import monotonic, sleep

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_expand import controls, restore
from .v63_rescue import EVERY, PIN
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_panel import panel
from .v68_receiver import END, START, checkpoint
from .v68b_eval import CHECKS, assess, cache, weights
from .v68b_train import LAST, NEW, SEEDS, STEPS, plan
from .v68b_unit import probe
from .v68d_train import PRIOR, TARGETS, jobs, offset

TRACE = Path("reports/bi_liquid_v68_trace.json")
AGES = tuple(range(START, LAST + 1, EVERY))


def validate(info, seed, tag, streams, old):
    n = offset(tag)
    require(
        info["seed"] == seed
        and info["tag"] == tag
        and info["fork"] == n
        and info["targets"] == TARGETS
        and info["prefix"] == digest(streams[seed][:n])
        and info["suffix"] == digest(streams[NEW][n:]),
        "Wrong training stream",
    )
    require(
        tuple(map(int, info["hashes"])) == (*range(n, START, EVERY), *STEPS)
        and tuple(map(int, info["losses"])) == tuple(range(n + EVERY, LAST + 1, EVERY))
        and info["hashes"][str(n)] == old[str(n)],
        "Unmatched history",
    )


def evaluate(folder, small, n, tag, x, y, direction, other, old, prior):
    base = checkpoint(small, folder, START).cuda()
    early = cache(base, x)
    extra = cache(base, other)
    initial = weights(base)
    trace = {}
    for step in range(n, LAST + 1, EVERY):
        model = checkpoint(small, folder, step).cuda()
        row = assess(base, model, early, y, direction, detail=step in CHECKS)
        if step < START:
            # Only use forward-in-time layer substitutions.
            row.pop("first")
            row.pop("recurrence")
        else:
            change = weights(model) - initial
            row["first_norm"] = round(change.norm().item(), 7)
            row["fc_norm"] = round(change[:, 384:].norm().item(), 7)
        if step in CHECKS:
            row["unit"] = probe(base, model, early, y, direction)
            require(row["unit"]["full"]["prefers_negative"] == row["prefers_negative"], "Sign probe drift")
        if step in (END, 1536, LAST):
            row["reassigned"] = assess(base, model, extra, y, direction)
        if step == n:
            ref = old[str(step)]
            require(row["native"] == ref["native"] and row["D"] == ref["cells"]["1.1111"]["D"], "Fork score drift")
        if tag == str(START):
            require(all(row[k] == v for k, v in prior["trace"][str(step)].items()), "v6.8C response drift")
        trace[str(step)] = row
    return trace


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(PRIOR)
    old = read(TRACE)["records"]
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    other, labels, _, _ = panel(a)
    require(
        digest(x.cpu()) == ref["prompts"]
        and digest(other) == ref["reassigned"]
        and digest(y.cpu()) == digest(labels.cpu()) == ref["labels"],
        "Panel drift",
    )
    streams = plan(load(a.tokenizer), read(PIN)["parents"]["1701"])
    sources = {r["seed"]: r for r in controls(a.rescue)}
    records = {s: {} for s in SEEDS}
    for seed, tag in jobs():
        folder = a.out / f"{seed}.{tag}"
        verified = folder / "verified.json"
        deadline = monotonic() + a.wait
        while not verified.exists() and monotonic() < deadline:
            sleep(2)
        info = read(verified)
        manifest = read(a.replay / str(seed) / "verified.json")["hashes"]
        validate(info, seed, tag, streams, manifest)
        prior = ref["records"][str(seed)]["preserved"]
        if tag == str(START):
            require(info["hashes"] == prior["hashes"] and info["losses"] == prior["losses"], "v6.8C replay drift")
        dest = folder / "scores.json"
        if dest.exists():
            saved = read(dest)
            require(
                all(saved[k] == v for k, v in info.items())
                and saved["prompts"] == ref["prompts"]
                and saved["reassigned"] == ref["reassigned"]
                and saved["labels"] == ref["labels"],
                "Stale scores",
            )
            trace = saved["trace"]
        else:
            small = restore(a.root, a.rescue, sources[seed])
            trace = evaluate(folder, small, offset(tag), tag, x, y, direction, other.cuda(), old[str(seed)], prior)
            save(
                dest,
                dict(**info, trace=trace, prompts=ref["prompts"], reassigned=ref["reassigned"], labels=ref["labels"]),
            )
        require(tuple(map(int, trace)) == tuple(range(offset(tag), LAST + 1, EVERY)), "Missing score")
        records[seed][tag] = dict(**info, trace=trace)
        print(
            seed,
            tag,
            [
                (i, trace[str(i)]["D"], trace[str(i)]["aligned"], trace[str(i)]["corrected"]["groups"])
                for i in (START, 1536, LAST)
            ],
            flush=True,
        )
    save(
        a.report,
        dict(stream=NEW, prompts=ref["prompts"], labels=ref["labels"], reassigned=ref["reassigned"], records=records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "replay", "cache", "out", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait for each training branch")
    run(parser.parse_args())
