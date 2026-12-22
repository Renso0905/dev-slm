"""Compare two and four passes at fixed gain on a new story block and eight new orders."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .balance_probe import PRIMARY, extend, fresh
from .context_play import BATCH, STEPS, WIDTH
from .context_probe import ALL_SPLITS
from .nextlat_v49 import HOLDOUT, digest, windows
from .nextlat_v49 import WIDTH as STORY_WIDTH
from .pass_report import require
from .pass_train import save
from .study_efficiency import ROWS
from .study_v4111 import filtered
from .supplied import load
from .v5_report import read
from .v6_probe import battery_rows
from .v62 import Context6
from .v62_depth import followup
from .v62_eval import ORDERS, confirmation_rows
from .v63_expand import PLAN, name
from .v63_gain import path


def new_panels(tok, cache):
    train, test = windows(*filtered(None, cache), tok, 2 * ROWS + 2 * STEPS * BATCH, 8 * HOLDOUT, STORY_WIDTH)
    prefixes = torch.cat((train[:, :WIDTH], test[:, :WIDTH]))
    require(len(set(map(tuple, prefixes.tolist()))) == len(prefixes), "Duplicate story prefix")
    blocks = test.split(HOLDOUT)
    require(digest(blocks[6]) == read(Path("reports/bi_liquid_v63_gain.json"))["reserve"]["story"], "Story drift")
    known = battery_rows(tok)
    known.update(confirmation_rows(tok, known))
    extend(tok, known, "monitor_", seed=630100, split="screen")
    for i in range(len(ORDERS)):
        split = ALL_SPLITS[i % len(ALL_SPLITS)]
        for start in (612300, 611000, 632100, 633100):
            for surface in PRIMARY:
                known[f"{start + i}_{surface}"] = fresh(surface, seed=start + i, split=split)
    orders = {}
    for i, keys in enumerate(ORDERS):
        extend(tok, known, f"{634100 + i}_", seed=634100 + i, split=ALL_SPLITS[i % len(ALL_SPLITS)])
        for key, surface in zip(keys, PRIMARY, strict=True):
            rows = known[f"{634100 + i}_{surface}"]
            orders[key] = (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
    return dict(fresh=blocks[3], confirmation=blocks[7]), orders


def run(a):
    tok = load(a.tokenizer)
    held, orders = new_panels(tok, a.cache)
    report = read(a.report)
    results = {}
    for (lineage, seed), row in zip(PLAN, report["records"], strict=True):
        system = Context6.load(a.out / f"{name(seed)}.pt")
        require((row["seed"], system.memory.seed) == (seed, lineage), "Assignment drift")
        require(system.metadata()["fingerprint"] == row["fingerprint"], "Wrong endpoint")
        model = path(system, 5).cuda()
        scores = {}
        for depth, key in ((2, "two_0625"), (4, "four_0625")):
            raw = followup(model, tok, held, orders, depth)
            reference = row["settings"][key]
            require(raw["fresh"]["correct"] == reference["hits"] and raw["fresh"]["nll"] == reference["nll"], "Drift")
            scores[depth] = dict(
                hits=raw["confirmation"]["correct"],
                nll=raw["confirmation"]["nll"],
                reorders=sum(map(len, raw["solved"])),
            )
        model.cpu()
        results[seed] = scores
        print(seed, scores, flush=True)
    totals = {
        d: dict(
            hits=sum(s[d]["hits"] for s in results.values()),
            nll=mean(s[d]["nll"] for s in results.values()),
            reorders=sum(s[d]["reorders"] for s in results.values()),
        )
        for d in (2, 4)
    }
    print(totals, flush=True)
    save(
        a.dest,
        dict(
            story=digest(held["confirmation"]),
            orders=digest(torch.cat([ids.cpu() for _, ids in orders.values()])),
            seeds=results,
            totals=totals,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "cache", "out", "report", "dest"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
