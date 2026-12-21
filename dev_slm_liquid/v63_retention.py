"""Follow solved group identities from the actual #93 source into each continuation."""

import argparse
from pathlib import Path

from .bundle_v49 import SEEDS
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import start, stories
from .v63_audit import HISTORY, evaluate, panels
from .wheels import LOOPS


def overlap(before, after):
    return dict(kept=len(before & after), lost=len(before - after), added=len(after - before))


def compare(parent, other):
    def keys(orders):
        require(len(orders) == 8, "Expected all reorders")
        return {(i, g) for i, groups in enumerate(orders) for g in groups}

    return dict(
        groups=overlap(set(parent["solved"]), set(other["solved"])),
        reorders=overlap(keys(parent["followup"]["solved"]), keys(other["followup"]["solved"])),
    )


def run(a):
    tok = load(a.tokenizer)
    _, held = stories(tok, a.cache, confirmation=True)
    history = read(HISTORY)
    primary, orders = panels(tok, held, history)
    gain = read(a.gain)
    selected = gain["selected"]
    results = {}
    for seed in SEEDS:
        ref = history["seeds"][str(seed)]
        source = start(a, seed, "3M", None)
        fp = source.metadata()["fingerprint"]
        require(fp == ref["depth"]["source"], "Wrong #93 source")
        parent, _ = evaluate(source.neural, tok, held, primary, orders, LOOPS)
        changes = {}
        for key in ("3M", "6M", "depth"):
            row = ref[key]
            changes[key] = compare(parent, dict(solved=row["solved"], followup=row["orders"]))
        changes[selected] = compare(parent, gain["intermediate"][selected][str(seed)])
        results[seed] = dict(source=fp, parent=parent, changes=changes)
        print(seed, parent["followup"]["fresh"], parent["wheels"], changes, flush=True)
    save(a.dest, dict(selected=selected, seeds=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "balanced", "gain", "dest"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
