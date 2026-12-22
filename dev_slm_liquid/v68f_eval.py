"""v6.8F. Compare three fixed histories under five matched rehearsal continuations."""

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
from .v68b_train import LAST, NEW
from .v68d_train import TARGETS
from .v68e_eval import AGES, evaluate, strong, total
from .v68e_train import LATE, SEED, generate
from .v68f_train import COLUMNS, HISTORIES, JOIN, PREVIOUS, RUNS, SOURCE, archived, trajectory

SELECTED = {"1152": 680502, "960": NEW, "672": SOURCE}


def validate(info, data, tail, fp):
    require(
        tail in RUNS
        and info["seed"] == SEED
        and info["tail"] == tail
        and info["fork"] == JOIN
        and info["targets"] == TARGETS
        and info["prefix"] == digest(data[:JOIN])
        and info["suffix"] == digest(data[JOIN:])
        and info["full"] == digest(data),
        "Run mismatch",
    )
    require(
        info["hashes"][str(JOIN)] == fp
        and tuple(map(int, info["hashes"])) == tuple(range(JOIN, LAST + 1, EVERY))
        and tuple(map(int, info["losses"])) == tuple(range(JOIN + EVERY, LAST + 1, EVERY)),
        "Incomplete trajectory",
    )


def summary(trace):
    end = trace[str(LAST)]
    return dict(
        late=[trace[str(i)]["corrected"]["groups"] for i in LATE],
        mean=round(total(trace) / len(LATE), 7),
        strong=strong(trace),
        aligned=end["aligned"],
        D=end["D"],
        corrected=end["corrected"]["groups"],
        native=end["native"]["groups"],
        reversed=end["reversed"]["groups"],
        reassigned=end["reassigned"]["corrected"]["groups"],
    )


def compare(matrix):
    require(
        set(matrix) == set(HISTORIES) and all(set(row) == set(COLUMNS) for row in matrix.values()), "Incomplete matrix"
    )
    stats = {}
    for h, row in matrix.items():
        others = [row[s] for s in COLUMNS if s != SELECTED[h]]
        stats[h] = dict(
            excluded=SELECTED[h],
            strong=sum(int(r["strong"]) for r in others),
            mean=round(sum(sum(r["late"]) for r in others) / (len(others) * len(LATE)), 7),
        )
    differences = {}
    for s in COLUMNS:
        current = sum(matrix["672"][s]["late"])
        differences[s] = {h: round((current - sum(matrix[h][s]["late"])) / len(LATE), 7) for h in ("1152", "960")}
    return dict(leave_discovery_out=stats, differences=differences)


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(PREVIOUS)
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
    rows = archived(streams)
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records = {}
    for tail in RUNS:
        dest = a.out / str(tail)
        deadline = monotonic() + a.wait
        while not (dest / "verified.json").exists() and monotonic() < deadline:
            sleep(2)
        info = read(dest / "verified.json")
        validate(info, trajectory(streams, "672", tail), tail, rows["672"][SOURCE]["hashes"][str(JOIN)])
        trace = evaluate(small, dest, x, y, direction, other.cuda(), "672", None)
        require(tuple(map(int, trace)) == AGES, "Wrong trace")
        record = dict(**info, trace=trace)
        rows["672"][tail] = records[tail] = record
        print(tail, summary(trace), flush=True)
    require(len({r["moments"] for r in records.values()}) == 1, "Different optimizer histories")
    matrix = {h: {s: summary(rows[h][s]["trace"]) for s in COLUMNS} for h in HISTORIES}
    stats = compare(matrix)
    print(stats, flush=True)
    save(
        a.report,
        dict(
            prompts=ref["prompts"],
            labels=ref["labels"],
            reassigned=ref["reassigned"],
            prefixes={h: digest(trajectory(streams, h, NEW)[:JOIN]) for h in HISTORIES},
            tails={s: digest(streams[s][JOIN:]) for s in COLUMNS},
            matrix=matrix,
            stats=stats,
            records=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "rescue", "cache", "out", "report"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait per continuation")
    run(parser.parse_args())
