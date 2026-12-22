"""Replicate the suffix follow-up on the other two frozen reader lineages, without tuning."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v62 import Context6
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand import PLAN
from .v63_expand_eval import scores
from .v63_gain import path
from .v64_eval import DEPTH, prompts
from .v64_train import label
from .v65_align import FOLLOWUP, SEED, STEPS, fit, parser, practice
from .v65_align_eval import natural, restore
from .v65_cross import READER
from .v65_seed import ARCHIVE, prepare
from .v65_suffix_check import omit_pair, reserve


def run(a):
    require(not a.report.exists(), "Existing report")
    tok = load(a.tokenizer)
    text, stories_held = stories(tok, a.cache, confirmation=True)
    train, held, new = reserve(tok, text)
    rows, stats = practice(tok, text, train, held)
    manifest = dict(stream=digest(rows), stats=stats, steps=STEPS, seed=SEED)
    require(read(a.dest / "practice.json") == manifest, "Changes to the practice stream")
    archived = read(ARCHIVE)
    records = {}
    # Fit every replication before scoring any of them.
    for (reader, seed), ref in zip(PLAN, archived["records"]["remap"], strict=True):
        if reader == READER:
            continue
        key = label(seed, "remap")
        system = Context6.load(a.trials / f"{key}.pt")
        meta = system.metadata()
        require(
            meta["seed"] == reader == ref["reader"]
            and ref["seed"] == seed
            and meta["fingerprint"] == ref["fingerprint"],
            "Replication source drift",
        )
        state, info = fit(path(system, 5).eval(), FOLLOWUP, rows.cuda())
        with (a.dest / f"{key}.suffix.pt").open("xb") as out:
            torch.save(state, out)
        save(a.dest / f"{key}.suffix.json", dict(source=ref["fingerprint"], arm=FOLLOWUP, **info))
        records[key] = dict(reader=reader, seed=seed, info=info)
        print("Fitted", key, flush=True)
    views, labels, _ = prepare(a, archived)
    batches, other = prompts(tok, train, new)
    require(torch.equal(labels.cpu(), other), "Unpaired questions")
    inputs = dict(
        familiar=views["archive"][0].cuda(),
        held=views["archive"][1].cuda(),
        reordered=views["reordered"][1].cuda(),
        new=batches["held"].cuda(),
    )
    primary, orders = panels(tok, stories_held, read(HISTORY))
    for key, row in records.items():
        base = path(Context6.load(a.trials / f"{key}.pt"), 5).eval()
        ref = next(r for r in archived["records"]["remap"] if r["seed"] == row["seed"])
        for arm in ("base", FOLLOWUP, "without_pair"):
            m, _ = restore(base, ref["fingerprint"], a.dest, key, "base" if arm == "base" else FOLLOWUP)
            if arm == "without_pair":
                omit_pair(m)
            before = _fingerprint(m)
            results = {}
            if arm != "without_pair":
                results["standard"] = scores(evaluate(m, tok, stories_held, primary, orders, DEPTH)[0])
            m.cuda()
            for panel, x in inputs.items():
                results[panel] = natural(m, x, labels)
            require(_fingerprint(m.cpu()) == before, "Changed during scoring")
            if arm == "base":
                for k in ("words", "pairs", "groups"):
                    require(results["held"][k] == ref["held"]["natural"][k], "Archived score drift")
            row[arm] = results
            print(key, arm, *[results[k]["groups"] for k in inputs], flush=True)
    save(a.report, dict(stream=manifest["stream"], pool=digest(new), records=records))


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    run(p.parse_args())
