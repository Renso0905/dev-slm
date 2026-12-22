"""Select a common inference gain on historical panels, then check new stories and permutations."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .balance_memory import Sessions
from .balance_probe import PRIMARY, extend
from .balance_report import LIVE
from .bundle_v49 import SEEDS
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
from .v6_balanced import Balanced6
from .v6_probe import battery_rows
from .v6_train import stories
from .v62 import Context6
from .v62_depth import followup
from .v62_eval import ORDERS, confirmation_rows
from .v63_audit import HISTORY, evaluate, half, panels
from .v63_trace import transfer_panel

AUDIT = Path("reports/bi_liquid_v63_audit.json")
SETTINGS = tuple((name, n, g) for name, n in (("6M", 4), ("depth", 2), ("depth", 4)) for g in (4, 5, 6, 7, 8))


class FixedGain(torch.nn.Module):
    def __init__(self, eighths):
        super().__init__()
        require(eighths in (4, 5, 6, 7), "Unexpected input gain")
        self.value = eighths / 8

    def forward(self, x):
        return self.value


def path(system, g):
    if g == 8:
        return system.neural
    model = half(system)
    model.gates["pre"] = FixedGain(g)
    return model.eval()


def endpoint(a, seed, name):
    system = (
        Balanced6.load(a.six / f"{seed}.6M.mixed.pt")
        if name == "6M"
        else Context6.load(a.context / f"{seed}.v62.{name}.pt")
    )
    require(system.metadata()["fingerprint"] == read(HISTORY)["seeds"][str(seed)][name]["fingerprint"], "Model drift")
    return system


def summary(rows):
    require(len(rows) == len(SEEDS), "Missing seeds")
    return dict(
        hits=sum(x["followup"]["fresh"]["correct"] for x in rows),
        nll=mean(x["followup"]["fresh"]["nll"] for x in rows),
        groups=sum(len(x["solved"]) for x in rows),
        wheels=sum(x["wheels"] for x in rows),
        reordered=sum(sum(map(len, x["followup"]["solved"])) for x in rows),
    )


def passes(row):
    return (
        row["hits"] >= 21873
        and row["nll"] <= 2.80
        and row["wheels"] >= 420
        and row["groups"] >= 21
        and row["reordered"] >= 162
    )


def rank(row):
    language = row["hits"] >= 21873 and row["nll"] <= 2.80
    return (
        passes(row),
        language and row["wheels"] >= 420,
        language,
        row["groups"],
        row["reordered"],
        row["wheels"],
        row["hits"],
    )


def reserve(tok, cache, held):
    train, test = windows(*filtered(None, cache), tok, 2 * ROWS + 2 * STEPS * BATCH, 7 * HOLDOUT, STORY_WIDTH)
    prefixes = torch.cat((train[:, :WIDTH], test[:, :WIDTH]))
    require(len(set(map(tuple, prefixes.tolist()))) == len(prefixes), "Story overlap")
    blocks = test.split(HOLDOUT)
    require(torch.equal(blocks[5], held["confirmation"]), "Story block drift")
    known = battery_rows(tok)
    known.update(confirmation_rows(tok, known))
    extend(tok, known, "monitor_", seed=630100, split="screen")
    orders = {}
    for i, keys in enumerate(ORDERS):
        extend(tok, known, f"new_{i}_", seed=632100 + i, split=ALL_SPLITS[i % len(ALL_SPLITS)])
        for key, name in zip(keys, PRIMARY, strict=True):
            rows = known[f"new_{i}_{name}"]
            orders[key] = (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
    return blocks[6], orders


def verify_selected(a, tok, chosen, stored, held, primary, orders):
    """Replay the selected setting and check unfamiliar surfaces and live protected memory."""
    name, n, g = chosen
    surfaces = battery_rows(tok)
    checks = {}
    for seed in SEEDS:
        system = endpoint(a, seed, name)
        meta = system.metadata()
        live = Sessions(system.memory, tok)
        before = live.measure()
        model = path(system, g)
        replay, _ = evaluate(model, tok, held, primary, orders, n)
        require(replay == stored[seed], "Selected setting replay drift")
        transfer = transfer_panel(model.cuda(), tok, surfaces, n)
        model.cpu()
        live.revise()
        after = live.measure()
        require(before == after == LIVE and system.metadata() == meta, "Protected memory or endpoint changed")
        checks[seed] = dict(before=before, after=after, transfer=transfer)
        print("Verified", seed, transfer, flush=True)
    return checks


def run(a):
    require(not a.dest.exists(), "Refusing to overwrite")
    tok = load(a.tokenizer)
    _, held = stories(tok, a.cache, confirmation=True)
    history = read(HISTORY)
    require(digest(held["fresh"]) == history["held"]["fresh"], "Panel drift")
    primary, orders = panels(tok, held, history)
    audit = read(AUDIT)["seeds"]
    rows = {}
    settings = {}
    totals = {}
    for name, n, g in SETTINGS:
        key = f"{name}_{n}_{g}"
        settings[key] = (name, n, g)
        records = {}
        for seed in SEEDS:
            if g in (4, 8):
                suffix = "_half" if g == 4 else ""
                row = audit[str(seed)]["scores"][f"{name}{suffix}_{n}"]
            else:
                model = path(endpoint(a, seed, name), g)
                row, _ = evaluate(model, tok, held, primary, orders, n)
            records[seed] = row
        rows[key] = records
        totals[key] = summary(list(records.values()))
        print(key, totals[key], flush=True)
    selected = max(totals, key=lambda k: rank(totals[k]))
    print("Locked", selected, passes(totals[selected]), flush=True)
    seventh, new_orders = reserve(tok, a.cache, held)
    # Only after selection, replay the fixed-depth control at the same gain and inference depth.
    _, depth, gain = settings[selected]
    matched = f"control_{depth}_{gain}"
    settings[matched] = ("control", depth, gain)
    rows[matched] = {
        seed: evaluate(path(endpoint(a, seed, "control"), gain), tok, held, primary, orders, depth)[0] for seed in SEEDS
    }
    print("Matched", matched, summary(list(rows[matched].values())), flush=True)
    confirmed = {}
    for key in dict.fromkeys((selected, matched, "6M_4_8", "6M_4_4", "depth_4_4", "depth_2_4")):
        name, n, g = settings[key]
        rec = {}
        for seed in SEEDS:
            model = path(endpoint(a, seed, name), g)
            result = followup(model.cuda(), tok, dict(fresh=held["fresh"], confirmation=seventh), new_orders, n)
            model.cpu()
            require(result.pop("fresh") == rows[key][seed]["followup"]["fresh"], "Fresh replay drift")
            rec[seed] = result
        confirmed[key] = rec
        print("Confirm", key, sum(sum(map(len, r["solved"])) for r in rec.values()), flush=True)
    save(
        a.dest,
        dict(
            selected=selected,
            checks=verify_selected(a, tok, settings[selected], rows[selected], held, primary, orders),
            passed=passes(totals[selected]),
            totals=totals,
            matched=dict(key=matched, rows=rows[matched]),
            intermediate={k: rows[k] for k in totals if settings[k][2] not in (4, 8)},
            reserve=dict(
                story=digest(seventh),
                orders=digest(torch.cat([t.cpu() for _, t in new_orders.values()])),
                scores=confirmed,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "cache", "six", "context", "dest"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
