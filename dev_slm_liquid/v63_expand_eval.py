"""Score all six 6M continuations against their own 3M controls on pinned development panels."""

from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch

from .balance_probe import fresh
from .balance_report import LIVE
from .context_probe import ALL_SPLITS
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_probe import NEW, battery_rows
from .v6_train import POSITIONS, stories
from .v62 import Context6
from .v62_depth import followup
from .v63_audit import HISTORY, evaluate, panels
from .v63_controls import benchmark
from .v63_expand import PLAN, controls, name, parser, restore
from .v63_gain import path, reserve
from .v63_matcher import monitor
from .v63_rescue import PIN
from .v63_retention import compare
from .v63_trace import masses, observe, scalar, transfer_panel

PRIMARY = "two_0625"
SETTINGS = {PRIMARY: (2, 5), "four_0625": (4, 5), "two_full": (2, 8), "four_full": (4, 8)}
SURFACES = ("original", "new_words", "BXA", "BAX")


def transfer_orders(tok, known):
    """Exploratory replication of the surface check after seeing the first fit."""
    seen = {tuple(tok.encode(r.prompt)) for rows in known for r in rows}
    result = []
    for i in range(8):
        split = ALL_SPLITS[i % len(ALL_SPLITS)]
        panel = {key: fresh(key, seed=633100 + i, split=split) for key in SURFACES}
        for rows in panel.values():
            require([r.answer for r in rows] == [r.answer for r in panel["original"]], "Unpaired answers")
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                x, y = tuple(tok.encode(a.prompt)), tuple(tok.encode(b.prompt))
                targets = set(tok.encode(" " + a.answer + " " + b.answer))
                require(len(x) == 63 and x[-3:] == y[-3:] and Counter(x) == Counter(y), "Mismatched twins")
                require(x != y and x not in seen and y not in seen, "Repeated prompt")
                require(len(targets) == 2 and not targets.intersection(x), "Answer in prompt")
                seen.update((x, y))
        result.append(panel)
    return result


def repeat_transfer(model, tok, repeats, depth):
    rows = [transfer_panel(model, tok, panel, depth) for panel in repeats]
    return {key: [len(r[key]["groups"]) for r in rows] for key in SURFACES}


def scores(row):
    follow = row["followup"]
    return dict(
        hits=follow["fresh"]["correct"],
        nll=follow["fresh"]["nll"],
        groups=len(row["solved"]),
        reorders=sum(map(len, follow["solved"])),
        wheels=row["wheels"],
    )


def totals(rows):
    require(len(rows) == len(PLAN), "Missing scores")
    counts = {key: sum(x[key] for x in rows) for key in ("hits", "groups", "reorders", "wheels")}
    return dict(**counts, nll=mean(x["nll"] for x in rows), above_40=sum(x["match"] > 0.40 for x in rows))


def gates(row):
    return dict(
        story=row["hits"] >= 43_746,
        loss=row["nll"] <= 2.80,
        groups=row["groups"] >= 42,
        reorders=row["reorders"] >= 324,
        wheels=row["wheels"] >= 840,
    )


def verify(meta, fit, plan, source):
    require(all(fit[k] == v for k, v in {**meta, **plan}.items()), "Wrong bundle or plan")
    require(meta["variant"] == "depth" and meta["entries"] == 5_992_697, "Wrong variant")
    require(meta["seed"] == source["parent"] and plan["training_seed"] == source["seed"], "Wrong seed")
    require(plan["source"] == source["stages"]["balanced"]["fingerprint"], "Wrong 3M source")
    require(fit["before"] == fit["after"] == LIVE and fit["positions"] == POSITIONS, "Memory or budget drift")
    require(len(fit["loss_by_64"]) == 24 and fit["start"] != fit["fingerprint"], "Incomplete training")


def prepare_panels(tok, cache):
    _, held = stories(tok, cache, confirmation=True)
    history = read(HISTORY)
    require(digest(held["fresh"]) == history["held"]["fresh"], "Story drift")
    primary, orders = panels(tok, held, history)
    seventh, extra = reserve(tok, cache, held)
    pin = read(Path("reports/bi_liquid_v63_gain.json"))["reserve"]
    require(digest(seventh) == pin["story"], "Reserve story drift")
    require(digest(torch.cat([t.cpu() for _, t in extra.values()])) == pin["orders"], "Reserve order drift")
    ids, mask = monitor(tok)
    require(digest(ids) == read(PIN)["monitor"], "Matcher panel drift")
    known = list(battery_rows(tok).values()) + [rows for data in (orders, extra) for rows, _ in data.values()]
    return held, primary, orders, seventh, extra, ids.cuda(), mask.cuda(), transfer_orders(tok, known)


def score_one(a, source, plan, tok, prepared):
    held, primary, orders, seventh, extra, ids, mask, repeats = prepared
    seed = source["seed"]
    fit = read(a.out / f"{name(seed)}.json")
    system = Context6.load(a.out / f"{name(seed)}.pt")
    meta = system.metadata()
    verify(meta, fit, plan, source)
    small = restore(a.root, a.rescue, source)
    require(meta["parent"] == small.metadata()["parent"], "Changed reader")
    parent, _ = evaluate(small.neural, tok, held, primary, orders, 4)
    require(parent == source["score"], "Parent replay drift")
    baseline = dict(**scores(parent), match=source["stages"]["balanced"]["end"]["match"])
    surfaces = battery_rows(tok)
    baseline["transfer"] = transfer_panel(small.neural.cuda(), tok, surfaces, 4)
    baseline["repeat"] = repeat_transfer(small.neural, tok, repeats, 4)
    small.neural.cpu()
    record = dict(
        seed=seed,
        reader=source["parent"],
        plan=plan,
        fingerprint=meta["fingerprint"],
        seconds=fit["seconds"],
        before=fit["before"],
        after=fit["after"],
        baseline=baseline,
        settings={},
    )
    for key, (depth, eighths) in SETTINGS.items():
        model = path(system, eighths)
        score, _ = evaluate(model, tok, held, primary, orders, depth)
        model.cuda()
        match = scalar(masses(observe(model, ids, depth)[1], mask)["match"])
        row = dict(**scores(score), match=match, retention=compare(parent, score))
        record["settings"][key] = row
        if key == PRIMARY:
            check = followup(model, tok, dict(fresh=held["fresh"], confirmation=seventh), extra, depth)
            require(check["fresh"] == score["followup"]["fresh"], "Story replay drift")
            record["reserve"] = dict(
                hits=check["confirmation"]["correct"],
                nll=check["confirmation"]["nll"],
                reorders=sum(map(len, check["solved"])),
            )
            record["transfer"] = transfer_panel(model, tok, surfaces, depth)
            record["repeat"] = repeat_transfer(model, tok, repeats, depth)
            prompt = torch.tensor([tok.encode(surfaces[NEW[0]][0].prompt)], device="cuda")
            record["timing"] = {str(d): result for d, result in benchmark(model, prompt, (2, 4)).items()}
        model.cpu()
        print(seed, key, row, flush=True)
    require(system.metadata() == meta, "Evaluation changed weights")
    return record


def summary(records):
    require([(r["reader"], r["seed"]) for r in records] == list(PLAN), "Missing or reordered fit")
    aggregate = {key: totals([r["settings"][key] for r in records]) for key in SETTINGS}
    selected = aggregate[PRIMARY]
    retention = {}
    for metric in ("groups", "reorders"):
        changes = [r["settings"][PRIMARY]["retention"][metric] for r in records]
        retention[metric] = {k: sum(c[k] for c in changes) for k in ("kept", "lost", "added")}
    stages = {"3M": [r["baseline"] for r in records], "6M": records}
    transfer = {
        stage: {
            key: dict(
                original_panel=sum(len(r["transfer"][key]["groups"]) for r in rows),
                further_orders=sum(sum(r["repeat"][key]) for r in rows),
            )
            for key in SURFACES
        }
        for stage, rows in stages.items()
    }
    return dict(
        primary=PRIMARY,
        settings={k: dict(passes=d, input_gain=g / 8) for k, (d, g) in SETTINGS.items()},
        targets=len(records) * POSITIONS,
        baseline=totals([r["baseline"] for r in records]),
        totals=aggregate,
        gates=gates(selected),
        retention=retention,
        transfer=transfer,
        reserve=dict(
            hits=sum(r["reserve"]["hits"] for r in records),
            nll=mean(r["reserve"]["nll"] for r in records),
            reorders=sum(r["reserve"]["reorders"] for r in records),
        ),
        median_tokens_per_second={d: median(r["timing"][d]["tokens_per_second"] for r in records) for d in ("2", "4")},
        records=records,
    )


def run(a):
    require(not a.dest.exists(), "Existing scorecard")
    tok = load(a.tokenizer)
    prepared = prepare_panels(tok, a.cache)
    manifest = read(a.out / "plan.json")
    records = [
        score_one(a, source, plan, tok, prepared) for source, plan in zip(controls(a.rescue), manifest, strict=True)
    ]
    result = summary(records)
    result.update(device=torch.cuda.get_device_name(), torch=torch.__version__)
    print(result["totals"], result["gates"], flush=True)
    save(a.dest, result)


if __name__ == "__main__":
    p = parser()
    p.add_argument("dest", type=Path)
    run(p.parse_args())
