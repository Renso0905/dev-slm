"""Measure v6.8C responses against each seed's fixed 1,344 background and common reads."""

from pathlib import Path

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
from .v68_receiver import END, START, checkpoint
from .v68b_eval import CHECKS, arguments, assess, cache, weights
from .v68b_train import BATCH, LAST, NEW, SEEDS, STEPS, WIDTH, plan
from .v68b_unit import probe
from .v68c_train import ARMS, PRIOR

REPEAT = Path("reports/bi_liquid_v68b_repeat.json")


def validate(info, seed, arm, data, prior):
    require(
        info["seed"] == seed
        and info["arm"] == arm
        and info["window"] == digest(data[START:END])
        and info["suffix"] == digest(data[END:])
        and info["targets"] == (LAST - START) * BATCH * (WIDTH - 1)
        and tuple(map(int, info["hashes"])) == STEPS,
        "Unmatched history or budget",
    )
    for step, fp in info["hashes"].items():
        if int(step) == START or (arm == "preserved" and int(step) <= END):
            require(fp == prior["hashes"][step], "Changed history")


def evaluate(small, folder, base, batches, extra, y, direction, arm, prior, repeat):
    initial = weights(base)
    trace = {}
    for step in STEPS:
        key = str(step)
        current = checkpoint(small, folder, step).cuda()
        row = assess(base, current, batches, y, direction, detail=step in CHECKS)
        if step == START or (arm == "preserved" and step <= END):
            require(all(prior["trace"][key][k] == v for k, v in row.items()), "Prior response drift")
        delta = weights(current) - initial
        row["first_norm"] = round(delta.norm().item(), 7)
        row["fc_norm"] = round(delta[:, 384:].norm().item(), 7)
        if step in CHECKS:
            row["unit"] = probe(base, current, batches, y, direction)
            require(row["unit"]["full"]["prefers_negative"] == row["prefers_negative"], "Forced sign drift")
            if step in (END, LAST):
                row["reassigned"] = assess(base, current, extra, y, direction)
                if arm == "preserved" and step == END:
                    require(row["reassigned"] == repeat[key], "Reassignment drift")
            print(
                folder.name,
                step,
                row["first"],
                row["D"],
                row["aligned"],
                row["corrected"]["groups"],
                row["native"]["groups"],
                flush=True,
            )
        trace[key] = row
    return trace


def run(a):
    require(not a.report.exists(), "Existing report")
    ref, repeat = read(PRIOR), read(REPEAT)
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x, labels, _, _ = panel(a)
    require(
        digest(inputs["held"].cpu()) == ref["prompts"]
        and digest(x) == repeat["prompts"]
        and digest(labels.cpu()) == digest(y.cpu()) == ref["labels"],
        "Panel drift",
    )
    sources = {r["seed"]: r for r in controls(a.rescue)}
    stream = plan(load(a.tokenizer), read(PIN)["parents"]["1701"])[NEW]
    records = {s: {} for s in SEEDS}
    for arm in ARMS:
        for seed in SEEDS:
            folder = a.out / f"{seed}.{arm}"
            info = read(folder / "verified.json")
            prior = ref["records"][str(seed)]["independent"]
            validate(info, seed, arm, stream, prior)
            small = restore(a.root, a.rescue, sources[seed])
            base = checkpoint(small, folder, START).cuda()
            cached, extra = cache(base, inputs["held"]), cache(base, x.cuda())
            other = repeat["records"][str(seed)]["independent"]
            trace = evaluate(small, folder, base, cached, extra, y, direction, arm, prior, other)
            record = dict(**info, trace=trace)
            records[seed][arm] = record
            dest = folder / "scores.json"
            if dest.exists():
                require(read(dest) == record, "Replay drift")
            else:
                save(dest, record)
    save(
        a.report,
        dict(
            stream=NEW,
            prompts=ref["prompts"],
            reassigned=repeat["prompts"],
            labels=ref["labels"],
            moments=read(a.out / "moments.json"),
            records=records,
        ),
    )


if __name__ == "__main__":
    run(arguments(__doc__))
