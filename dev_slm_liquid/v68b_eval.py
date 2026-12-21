"""Frozen v6.8B evaluation. Compare native performance, own reads and fixed-background swaps."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_expand import controls, restore
from .v63_rescue import PIN
from .v63_trace import scalar
from .v65 import decode, encode, intervene, readout, score
from .v65_evidence import coding, counts, development_panels, evidence
from .v65_panels import routes
from .v65_seed import ARCHIVE
from .v68_parts import hybrid
from .v68_receiver import END, START, checkpoint, receiver
from .v68b_train import ARMS, BATCH, LAST, NEW, ORDER, SEEDS, STEPS, WIDTH, plan, windows

TRACE = Path("reports/bi_liquid_v68_trace.json")
CHECKS = (END, 1536, LAST)


@torch.inference_mode()
def cache(model, x):
    batches = []
    for i in range(0, len(x), 96):
        ids = x[i : i + 96]
        state = encode(model, ids, False)
        same = routes(ids)[0]
        mask = torch.zeros_like(state[3])
        mask[:, 3:60:5] = same / 3
        batches.append((ids, same, mask, state, readout(state[2], mask)))
    return batches


def response(margins):
    pos, neg = margins
    return (pos[:, 2] - neg[:, 2]) / 2


@torch.inference_mode()
def assess(base, current, batches, labels, direction, *, detail=False):
    models = [base, current, hybrid(base, current, "first")]
    if detail:
        models.extend([hybrid(current, base, "first"), hybrid(base, current, "fc")])
    records = defaultdict(list)
    for i, (ids, same, mask, early, fixed) in enumerate(batches):
        target = labels[96 * i : 96 * (i + 1)]
        state = encode(current, ids, False)
        out, f, values = state[:3]
        c = readout(values, mask)
        unit = torch.ones_like(c)
        pos, neg, plus, minus = (score(intervene(current, out, f, t), target) for t in (c, -c, unit, -unit))
        records["writes"].append(evidence(values, same)[0])
        records["pref"].append(plus[:, 2] - minus[:, 2])
        records["D"].append(response((pos, neg)))
        records["corrected"].append(pos[:, 0])
        records["reversed"].append(neg[:, 0])
        records["native"].append(score(decode(current, out), target)[:, 0])
        swaps = {"recurrence": "0010", "first": "0020"}
        if detail:
            swaps.update(receiver="1111", restore_first="1131", fc="0040")
        for name, key in swaps.items():
            pair = [score(receiver(models, [early, state], key, t)[0], target) for t in (fixed, -fixed)]
            records[name].append(response(pair))
    rows = {k: torch.cat(v) for k, v in records.items()}
    result = coding(rows.pop("writes"), direction, rows.pop("pref"))
    for k in ("corrected", "native", "reversed"):
        result[k] = counts(rows.pop(k).bool())
    return dict(**result, **{k: scalar(v) for k, v in rows.items()})


def check_control(row, old):
    require(row["native"] == old["native"], "Native drift")
    own = old["cells"]["1.1111"]
    require(all(own[k] == v for k, v in row["corrected"].items()), "Corrected drift")
    require(row["aligned"] == own["aligned"] and row["D"] == own["D"], "Response drift")
    require(row["recurrence"] == old["cells"]["0.0010"]["D"], "Recurrence drift")


def validate(record, seed, arm, streams):
    data = streams[seed]
    require(
        record["seed"] == seed
        and record["arm"] == arm
        and record["window"] == digest(windows(streams, seed)[arm])
        and record["suffix"] == digest(data[END:])
        and record["targets"] == (LAST - START) * BATCH * (WIDTH - 1)
        and tuple(map(int, record["hashes"])) == STEPS,
        "Unmatched continuation",
    )


def weights(m):
    return m.core.base.step[0].weight[:256].detach().cpu()


def similarity(delta, reference):
    return dict(
        norm=round(delta.norm().item(), 7),
        cosine=scalar(F.cosine_similarity(delta.flatten(), reference.flatten(), dim=0)),
    )


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(TRACE)
    panels, y, direction = development_panels(a, read(ARCHIVE))
    require(digest(panels["held"].cpu()) == ref["prompts"] and digest(y.cpu()) == ref["labels"], "Panel drift")
    sources = {r["seed"]: r for r in controls(a.rescue)}
    streams = plan(load(a.tokenizer), read(PIN)["parents"]["1701"])
    small = restore(a.root, a.rescue, sources[6302])
    donor = a.out / "6302.original"
    reference = weights(checkpoint(small, donor, END)) - weights(checkpoint(small, donor, START))
    records = {}
    for seed in SEEDS:
        small = restore(a.root, a.rescue, sources[seed])
        base = checkpoint(small, a.out / f"{seed}.original", START).cuda()
        cached = cache(base, panels["held"])
        archive = ref["records"][str(seed)]
        records[seed] = {}
        for arm in ARMS:
            folder = a.out / f"{seed}.{arm}"
            info = read(folder / "verified.json")
            validate(info, seed, arm, streams)
            require(
                info["hashes"][str(START)] == read(a.replay / str(seed) / "verified.json")["hashes"][str(START)],
                "Unmatched prefix",
            )
            trace = {}
            for step in STEPS:
                model = checkpoint(small, folder, step).cuda()
                row = assess(base, model, cached, y, direction, detail=step in CHECKS)
                delta = weights(model) - weights(base)
                row["layer_change"] = similarity(delta, reference)
                row["fc_change"] = similarity(delta[:, 384:], reference[:, 384:])
                if (arm == "original" or step == START) and str(step) in archive:
                    check_control(row, archive[str(step)])
                trace[step] = row
                if step in CHECKS:
                    print(
                        seed,
                        arm,
                        step,
                        row["first"],
                        row["D"],
                        row["aligned"],
                        row["corrected"]["groups"],
                        row["native"]["groups"],
                        flush=True,
                    )
            records[seed][arm] = dict(**info, trace=trace)
            scores = folder / "scores.json"
            if scores.exists():
                require(read(scores) == dict(**info, trace={str(k): v for k, v in trace.items()}), "Replay drift")
            else:
                save(scores, records[seed][arm])
    save(a.report, dict(independent=NEW, order=ORDER, prompts=ref["prompts"], labels=ref["labels"], records=records))


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("tokenizer", "root", "rescue", "replay", "cache", "out", "report"):
        parser.add_argument(name, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments(__doc__))
