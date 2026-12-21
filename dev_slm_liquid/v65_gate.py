"""Fit separate signed retrieval branches on the six original remapped Bi-Liquid BACA models."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v62 import Context6
from .v63_expand import PLAN
from .v63_gain import path
from .v64_train import label
from .v65_align import BRANCHES, CLOSED, FULL, SEED, STEPS, fit, parser, practice
from .v65_cross import READER, tag
from .v65_seed import ARCHIVE
from .v65_suffix_check import reserve


def originals(a, archived):
    for (reader, seed), ref in zip(PLAN, archived["records"]["remap"], strict=True):
        name = label(seed, "remap")
        system = Context6.load(a.trials / f"{name}.pt")
        meta = system.metadata()
        require(
            meta["seed"] == reader == ref["reader"]
            and ref["seed"] == seed
            and meta["fingerprint"] == ref["fingerprint"],
            "Original checkpoint drift",
        )
        key = tag(seed, seed) if reader == READER else name
        yield key, ref, path(system, 5).eval()


def setup(a):
    tok = load(a.tokenizer)
    text, stories_held = stories(tok, a.cache, confirmation=True)
    train, held, new = reserve(tok, text)
    rows, stats = practice(tok, text, train, held)
    manifest = dict(stream=digest(rows), stats=stats, steps=STEPS, seed=SEED)
    require(read(a.out / "practice.json") == manifest, "Changes to the practice stream")
    return tok, stories_held, train, new, rows, dict(practice=manifest, full=FULL, closed=CLOSED)


def run(a):
    *_, rows, config = setup(a)
    a.dest.mkdir(parents=True, exist_ok=False)
    save(a.dest / "config.json", config)
    rows = rows.cuda()
    for key, ref, base in originals(a, read(ARCHIVE)):
        for arm in BRANCHES:
            name = f"{key}.{arm}"
            print("Fitting", name, flush=True)
            state, info = fit(base, arm, rows)
            with (a.dest / f"{name}.pt").open("xb") as out:
                torch.save(state, out)
            save(a.dest / f"{name}.json", dict(source=ref["fingerprint"], arm=arm, **info))
            print(name, info["signed"], flush=True)
    print("All fits complete", flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
