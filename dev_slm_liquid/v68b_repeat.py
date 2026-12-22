"""Recheck the endpoints on reassigned cues, and compare matched weight changes."""

from pathlib import Path

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_expand import controls, restore
from .v65_seed import directions
from .v68_panel import panel
from .v68_receiver import END, START, checkpoint
from .v68b_eval import arguments, assess, cache, similarity, weights
from .v68b_train import ARMS, LAST, SEEDS
from .wheels import symbols

# Pairs with identical windows but different histories.
MATCHES = (("original", "exchanged"), ("exchanged", "original"), ("independent", "independent"))


def compare(changes):
    result = {}
    for a, b in MATCHES:
        x, y = changes[6301, a], changes[6302, b]
        result[f"6301.{a}.6302.{b}"] = similarity(x, y)["cosine"]
    for seed in SEEDS:
        for arm in ARMS[1:]:
            result[f"{seed}.original.{arm}"] = similarity(changes[seed, "original"], changes[seed, arm])["cosine"]
    return result


def run(a):
    require(not a.report.exists(), "Existing report")
    x, y, _, _ = panel(a)
    ref = read(Path("reports/bi_liquid_v68_panel.json"))
    require(digest(x) == ref["prompts"] and digest(y.cpu()) == ref["labels"], "Reassignment drift")
    direction = directions(x, symbols(load(a.tokenizer))[0]).cuda()
    sources = {r["seed"]: r for r in controls(a.rescue)}
    records, changes = {}, {}
    for seed in SEEDS:
        small = restore(a.root, a.rescue, sources[seed])
        base = checkpoint(small, a.out / f"{seed}.original", START).cuda()
        cached = cache(base, x.cuda())
        records[seed] = {}
        for arm in ARMS:
            rows = {}
            for step in (END, LAST):
                folder = a.out / f"{seed}.{arm}"
                current = checkpoint(small, folder, step).cuda()
                row = assess(base, current, cached, y, direction)
                if step == END:
                    changes[seed, arm] = (weights(current) - weights(base))[:, 384:]
                    if arm == "original":
                        old = ref["records"][str(seed)]
                        require(
                            row["native"] == old["native"]
                            and row["D"] == old["cells"]["1.1111"]["D"]
                            and row["recurrence"] == old["cells"]["0.0010"]["D"],
                            "Original drift",
                        )
                rows[step] = row
                print(seed, arm, step, row["first"], row["aligned"], row["corrected"]["groups"], flush=True)
            records[seed][arm] = rows
    save(a.report, dict(prompts=digest(x), records=records, cosine=compare(changes)))


if __name__ == "__main__":
    run(arguments(__doc__))
