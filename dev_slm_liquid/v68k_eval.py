"""Score all crossed continuations against the v6.8J panel and all intact controls."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v68_receiver import checkpoint
from .v68b_eval import cache
from .v68j_eval import measure, reference_panels
from .v68j_rules import LATE
from .v68j_train import codes
from .v68k_rules import decisions, summarize
from .v68k_train import LOCK, design, locked, validate


def grid(pair):
    for w in codes(1):
        yield w, (str(pair["start"]),)
        for mnr in codes(3):
            key = w + mnr
            yield key, (str(pair["start"] + 96), str(pair["end"]))
            for f in codes(1):
                yield key + f, LATE


def check_records(pair, records, old):
    require(set(records) == {k for k, _ in grid(pair)}, "Incomplete observations")
    for key, ages in grid(pair):
        rows = records[key]
        require(set(rows) == set(ages), "Wrong observation ages")
        if len(key) == 1 or key[0] == key[1]:
            require(rows == old[key[0] + key[2:]], "J control drift")
        base = old[key[0]][str(pair["start"])]["fixed"]["11"]
        for age, row in rows.items():
            require(row["fixed"]["00"] == base and ("reassigned" in row) == (age == "2304"), "Observation drift")
    json.dumps(records, allow_nan=False)


def score_pair(folder, pair, nodes, small, probe, panels, old):
    x, y, direction, anchor, other = panels
    reference = probe.state_dict()
    records = {}
    for key, ages in grid(pair):
        dest = folder / key
        require(read(dest / "verified.json") == nodes[key], "Replay metadata drift")
        records[key] = {}
        for age in ages:
            model = checkpoint(small, dest, int(age)).cuda()
            state = model.state_dict()
            require(
                reference.keys() == state.keys()
                and all(torch.equal(v, state[k]) for k, v in reference.items() if not k.startswith("core.")),
                "Non-Core drift",
            )
            fp = _fingerprint(model)
            if len(key) == 1:
                entry = model
                entry_fp = fp
                initial = cache(entry, x)
            row = measure(model, anchor, y, direction, (probe, entry, initial))
            if age == "2304":
                row["reassigned"] = measure(model, other, y, direction)
            require(_fingerprint(entry) == entry_fp and _fingerprint(model) == fp, "Model changed")
            records[key][age] = row
        print(folder.name, key, "scored", ages, flush=True)
    check_records(pair, records, old)
    return records


def run(a):
    spec, old, replay = design()
    prior = locked(Path("reports/bi_liquid_v68j.json"), spec["v68j"]["scores"])
    meta = read(a.out / "verified.json")
    require(
        not a.report.exists()
        and meta["plan_sha256"] == LOCK
        and read(a.out / "plan.json") == spec
        and meta["origin"] == replay["origin"]
        and meta["trees"].keys() == old["pairs"].keys(),
        "Wrong replay or output",
    )
    for name in old["pairs"]:
        validate(meta["trees"][name], replay["trees"][name])
    small, probe, panels, before, hashes, control = reference_panels(a, old)
    require(control == prior["control"], "J reference drift")
    records, stats = {}, {}
    for name, pair in old["pairs"].items():
        records[name] = score_pair(
            a.out / name, pair, meta["trees"][name], small, probe, panels, prior["pairs"][name]["records"]
        )
        require(_fingerprint(probe) == before, "Probe drift")
        stats[name] = summarize(records[name], pair, spec)
        print(name, "verified all J controls", flush=True)
    answers = decisions(stats)
    save(
        a.report, dict(plan_sha256=LOCK, panel=hashes, control=control, records=records, stats=stats, decisions=answers)
    )
    print(answers, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "probe", "out", "report"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
