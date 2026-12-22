"""Post-selection check of complete group intersections and wheel retention at fixed depths."""

import argparse
from pathlib import Path

import torch

from .balance_eval import language
from .balance_report import joint
from .bundle_v49 import SEEDS
from .interaction_probe import complete
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_probe import NEW, battery_rows
from .v6_train import stories
from .v62 import Context6
from .v62_eval import ORDERS, confirmation_rows
from .wheel_eval import predict, score
from .wheel_probe import PANELS, measure, panel

DEPTHS = (2, 4, 6, 8)


def groups(scores, metric):
    return sorted(set.intersection(*(complete({"pairs": row[metric]}) for row in scores)))


@torch.inference_mode()
def sweep(system, tok, panels):
    model = system.neural
    results = {
        n: {"wheels": sum(len(score(model, tok, panel(key, "audit"), n)["strict"]) for key in PANELS)} for n in DEPTHS
    }
    model.cuda()
    for n, result in results.items():
        scores = []
        for rows, ids in panels:
            _, words, ends = predict(model, ids, n)
            scores.append(measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok))
        result.update(solved=groups(scores, "pairs"), exact=groups(scores, "strict"))
    model.cpu()
    return results


@torch.inference_mode()
def followup(model, tok, held, orders, depth):
    result = {k: language(model, held[k].cuda(), loops=depth) for k in ("fresh", "confirmation")}
    solved = []
    for order in ORDERS:
        scores = []
        for key in order:
            rows, ids = orders[key]
            _, words, ends = predict(model, ids, depth)
            scores.append(measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok))
        solved.append(groups(scores, "pairs"))
    return dict(result, solved=solved)


def run(a):
    tok = load(a.tokenizer)
    _, held = stories(tok, a.cache, confirmation=True)
    standard = battery_rows(tok)
    orders = {
        key: (panel, torch.tensor([tok.encode(r.prompt) for r in panel], device="cuda"))
        for key, panel in confirmation_rows(tok, standard).items()
    }
    prepared = [
        (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
        for key, rows in standard.items()
        if key in NEW
    ]
    selected = read(a.scores / "selection.json")["selected"] + "_output"
    records = {}
    for seed in SEEDS:
        records[seed] = {}
        for name in ("control", "depth", selected):
            system = Context6.load(a.out / f"{seed}.v62.{name}.pt")
            row = read(a.scores / f"{seed}.{name}.json")["row"]
            require(system.metadata()["fingerprint"] == row["fingerprint"], "Wrong sweep model")
            scores = sweep(system, tok, prepared)
            require(
                scores[4]
                == dict(
                    wheels=sum(row["wheels"].values()),
                    solved=sorted(joint(row, NEW)),
                    exact=sorted(joint(row, NEW, "exact")),
                ),
                "Four-pass sweep drift",
            )
            model = system.neural.cuda()
            for n in (2, 4):
                scores[n]["followup"] = followup(model, tok, held, orders, n)
            model.cpu()
            confirm = read(a.scores / f"{seed}.{name}.confirm.json")["row"]
            require(
                scores[4]["followup"]
                == dict(
                    fresh=row["language"]["fresh"], confirmation=confirm["reserve"], solved=confirm["orders"]["solved"]
                ),
                "Four-pass follow-up drift",
            )
            records[seed][name] = scores
    save(a.scores / "depth.json", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "out", "scores", "cache"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
