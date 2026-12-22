"""Frozen scoring and paired stream contrasts for the v6.8E replication."""

import argparse
from pathlib import Path
from time import monotonic, sleep

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_expand import controls, restore
from .v63_rescue import PIN
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_panel import panel
from .v68_receiver import checkpoint
from .v68b_eval import assess, cache
from .v68b_train import LAST
from .v68e_train import ARMS, FRESH, LATE, REFERENCE, SEED, folder, generate, verify

BASE = 1632
AGES = (BASE, *LATE)


def total(trace):
    return sum(trace[str(i)]["corrected"]["groups"] for i in LATE)


def strong(trace):
    end = trace[str(LAST)]
    return total(trace) >= 34.5 * len(LATE) and end["aligned"] >= 0.80 and end["D"] > 0


def compare(traces):
    require(set(traces) == set(ARMS), "Missing or extra arm")
    sums = {arm: total(traces[arm]) for arm in ARMS}
    differences = {
        f"{a}-{b}": round((sums[a] - sums[b]) / len(LATE), 7)
        for a, b in (("960", "672"), ("960", "1152"), ("block", "960"))
    }
    return dict(
        means={k: round(v / len(LATE), 7) for k, v in sums.items()},
        differences=differences,
        win=sums["960"] > max(sums["672"], sums["1152"]),
        strong={arm: strong(traces[arm]) for arm in ARMS},
    )


def evaluate(small, dest, x, y, direction, other, arm, archived):
    base = checkpoint(small, dest, BASE).cuda()
    fixed = cache(base, x)
    if arm == "block":
        prior = archived["960"]["trace"]["1152"]
        control = assess(base, checkpoint(small, dest, 1152).cuda(), fixed, y, direction)
        require(
            all(prior[k] == control[k] for k in ("D", "aligned", "native", "corrected", "reversed")),
            "Block score drift",
        )
    trace = {}
    for i in AGES:
        model = base if i == BASE else checkpoint(small, dest, i).cuda()
        row = assess(base, model, fixed, y, direction, detail=i in (1728, LAST))
        if i == LAST:
            row["reassigned"] = assess(base, model, cache(base, other), y, direction)
        trace[str(i)] = row
    return trace


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(REFERENCE)
    archived = ref["records"][str(SEED)]
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    other, labels, _, _ = panel(a)
    require(
        digest(x.cpu()) == ref["prompts"]
        and digest(other) == ref["reassigned"]
        and digest(labels.cpu()) == digest(y.cpu()) == ref["labels"],
        "Panel drift",
    )
    streams = generate(load(a.tokenizer), read(PIN)["parents"]["1701"])
    plan = read(a.out / "plan.json")
    require(
        plan == dict(seed=SEED, streams={str(s): digest(streams[s]) for s in FRESH}, arms=list(ARMS), late=list(LATE)),
        "Wrong plan",
    )
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records, paired = {}, {}
    for stream in FRESH:
        rows = {}
        for arm in ARMS:
            dest = folder(a.out, stream, arm)
            deadline = monotonic() + a.wait
            while not (dest / "matched.json").exists() and monotonic() < deadline:
                sleep(2)
            manifest = verify(read(dest / "verified.json"), streams, stream, arm, archived)
            require(manifest == read(dest / "matched.json"), "Training manifest drift")
            path = dest / "scores.json"
            if path.exists():
                record = read(path)
                require(
                    record["manifest"] == manifest
                    and record["prompts"] == ref["prompts"]
                    and record["reassigned"] == ref["reassigned"]
                    and record["labels"] == ref["labels"],
                    "Stale scores",
                )
                trace = record["trace"]
            else:
                trace = evaluate(small, dest, x, y, direction, other.cuda(), arm, archived)
                save(
                    path,
                    dict(
                        manifest=manifest,
                        prompts=ref["prompts"],
                        reassigned=ref["reassigned"],
                        labels=ref["labels"],
                        trace=trace,
                    ),
                )
            require(tuple(map(int, trace)) == AGES, "Wrong checkpoint grid")
            rows[arm] = dict(**manifest, trace=trace)
            end = trace[str(LAST)]
            print(
                stream,
                arm,
                [trace[str(i)]["corrected"]["groups"] for i in LATE],
                end["aligned"],
                end["D"],
                end["native"]["groups"],
                end["reassigned"]["corrected"]["groups"],
                flush=True,
            )
        require(
            len({r["tail"] for r in rows.values()}) == 1 and len({r["full"] for r in rows.values()}) == len(ARMS),
            "Mismatched arms",
        )
        records[stream] = rows
        paired[stream] = compare({arm: r["trace"] for arm, r in rows.items()})
        print("Paired", stream, paired[stream], flush=True)
    save(
        a.report,
        dict(
            plan=plan,
            prompts=ref["prompts"],
            reassigned=ref["reassigned"],
            labels=ref["labels"],
            records=records,
            paired=paired,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "out", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait per arm")
    run(parser.parse_args())
