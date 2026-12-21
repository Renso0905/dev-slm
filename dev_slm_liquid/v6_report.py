"""Verify paired v6.0 runs against the streams, bundles and #93, then summarize every endpoint."""

import json
from pathlib import Path
from statistics import mean, median

import torch

from .balance_eval import language, reasoning
from .balance_probe import PANELS
from .balance_report import LIVE, check_row, joint, validate_vector
from .bundle_v49 import ENTRIES, SEEDS
from .context_report import METRICS
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .pass_report import require
from .reasoning_panels import KINDS, SUPPORTED
from .supplied import load
from .v5_report import MEMORY, counts, read, valid_positive
from .v6 import BACA6, TOTALS, WIDTHS
from .v6_eval import IDS
from .v6_probe import NEW, battery_rows
from .v6_train import ARMS, POSITIONS, PRIOR, UPDATES, args, start, stories, streams

SPLITS = ("confirm", "audit", "fresh")
MODES = ("1", "2", "4", "8", "uniform", "suffix")
NAMES = tuple(f"{tier}.{arm}" for arm in ARMS for tier in WIDTHS)


def validate_row(row):
    panels = row["panels"]
    check_row(dict(row, panels={k: v for k, v in panels.items() if k not in NEW}))
    for key in NEW:
        panel = panels[key]
        for mode in MODES:
            validate_vector(panel[mode])
        require(panel["suffix"][1] == 0, "Query shortcut")
        for metric in ("solved", "exact"):
            joint(row, [key], metric)
    require(set(row["language"]) == set(SPLITS), "Wrong story splits")
    for item in row["language"].values():
        valid_positive(item["nll"], item["rotated_nll"])
        counts(
            {k: item[k] for k in ("correct", "rotated_correct")},
            dict(correct=HOLDOUT * WIDTH, rotated_correct=HOLDOUT * WIDTH),
        )
    n = len(IDS)
    require(set(row["evidence"]) == set(KINDS), "Missing evidence condition")
    for k, v in row["evidence"].items():
        counts(v, dict(correct=n, abstain=n))
        if k not in SUPPORTED:
            require(v["correct"] == v["abstain"], "Invalid abstention")
    p = counts(row["phrase"], dict(both_words=2 * n, exact=2 * n, pairs=n))
    require(
        2 * p["pairs"] <= p["exact"] <= p["both_words"] and 0 <= row["two_tokens"] <= HOLDOUT, "Impossible generation"
    )


def check_seed(data):
    counts(data["bank"], MEMORY)
    require(set(data["reader"]) == set(NEW), "Incomplete reader")
    for modes in data["reader"].values():
        require(set(modes) == {"8", "zero_prompt"}, "Missing control")
        for v in modes.values():
            validate_vector(v)
    arms = data["arms"]
    require(set(arms) == {"prior", *NAMES}, "Missing endpoint")
    for row in arms.values():
        validate_row(row)
    for tier in WIDTHS:
        a, b = [arms[f"{tier}.{arm}"] for arm in ARMS]
        require(a["start"] == b["start"] and a["stream"] != b["stream"], "Unmatched controls")
        if tier == "3M":
            require(a["start"] == arms["prior"]["fingerprint"], "Baseline drift")
        for row in (a, b):
            require(
                row["entries"] == TOTALS[tier] == ENTRIES + row["trainable"] and row["positions"] == POSITIONS,
                "Budget mismatch",
            )
            require(row["before"] == row["after"] == LIVE, "Protected session failed")
            valid_positive(row["seconds"], row["peak_bytes"])
    for arm in ARMS:
        require(arms["3M." + arm]["stream"] == arms["5M." + arm]["stream"], "Different training data")


def collect(a, tok, seed, text, held):
    data = read(a.out / f"{seed}.reader.json")
    pin = read(PRIOR)["seeds"][str(seed)]
    require(data["parent"] == pin["parent"], "Wrong reader")
    raw = streams(tok, seed, text)
    arms = {}
    for name in ("prior", *NAMES):
        path = a.out / f"{seed}.{name}"
        row = read(Path(f"{path}.eval.json"))
        require(row.pop("held") == held, "Wrong story windows")
        if name == "prior":
            old = pin["arms"]["balanced"]
            require(
                all(row[k] == old[k] for k in ("fingerprint", "wheels"))
                and all(row[k][key] == val for k in ("panels", "language") for key, val in old[k].items()),
                "Replay drift",
            )
        else:
            tier, arm = name.split(".")
            fit = read(Path(f"{path}.json"))
            meta = BACA6.load(Path(f"{path}.pt")).metadata()
            initial = start(a, seed, tier, raw[arm][0, :, :-1]).metadata()
            require(
                all(meta[k] == initial[k] for k in meta if k != "fingerprint")
                and meta["fingerprint"] == row["fingerprint"] != initial["fingerprint"],
                "Bundle drift",
            )
            expected = dict(**meta, arm=arm, start=initial["fingerprint"], stream=digest(raw[arm]))
            require(
                all(fit[k] == v for k, v in expected.items()) and len(fit["loss_by_64"]) * 64 == UPDATES, "Fit drift"
            )
            valid_positive(*fit["loss_by_64"])
            row.update(
                {
                    k: fit[k]
                    for k in (
                        "start",
                        "entries",
                        "trainable",
                        "stream",
                        "positions",
                        "seconds",
                        "peak_bytes",
                        "before",
                        "after",
                    )
                }
            )
        arms[name] = row
    data["arms"] = arms
    check_seed(data)
    return data


def summarize(seeds, name, *, timing=True):
    rows = [s["arms"][name] for s in seeds]
    results = dict(
        groups={k: [len(joint(r, keys)) for r in rows] for k, keys in dict(**PANELS, new=NEW).items()},
        strict=[len(joint(r, NEW, "exact")) for r in rows],
        new={m: [sum(r["panels"][k][m][i] for r in rows for k in NEW) for i in range(len(METRICS))] for m in MODES},
        wheels=sum(sum(r["wheels"].values()) for r in rows),
        language={
            k: dict(
                nll=round(mean(r["language"][k]["nll"] for r in rows), 6),
                correct=sum(r["language"][k]["correct"] for r in rows),
            )
            for k in SPLITS
        },
        two_tokens=sum(r["two_tokens"] for r in rows),
        phrases=sum(r["phrase"]["exact"] for r in rows),
        supported=sum(r["evidence"][k]["correct"] for r in rows for k in SUPPORTED),
        abstain=sum(r["evidence"][k]["abstain"] for r in rows for k in KINDS if k not in SUPPORTED),
    )
    if timing and name != "prior":
        results.update(seconds=median(r["seconds"] for r in rows), peak_bytes=max(r["peak_bytes"] for r in rows))
    return results


def comparison(seeds, arm):
    pairs = [tuple(s["arms"][f"{tier}.{arm}"] for tier in WIDTHS) for s in seeds]
    sets = [(joint(a, NEW), joint(b, NEW)) for a, b in pairs]
    return dict(
        gained=[len(b - a) for a, b in sets],
        lost=[len(a - b) for a, b in sets],
        retained=[len(a & b) for a, b in sets],
        nll_delta=[round(b["language"]["fresh"]["nll"] - a["language"]["fresh"]["nll"], 6) for a, b in pairs],
    )


def ablate(system, tok, prepared, held):
    """Post-hoc dependence check on a disposable copy, never written back."""
    require(system.tier == "5M", "Expected the wider model")
    with torch.no_grad():
        system.neural.core.base.step[2].weight[:, WIDTHS["3M"] :].zero_()
    model = system.neural.cuda()
    scores = reasoning(model, tok, prepared)
    result = dict(groups=sorted(joint(dict(panels=scores), NEW)), language=language(model, held.cuda()))
    model.cpu()
    return result


def report(a):
    tok = load(a.tokenizer)
    text, tests = stories(tok, a.cache)
    held = {k: digest(v) for k, v in tests.items()}
    seeds = {seed: collect(a, tok, seed, text, held) for seed in SEEDS}
    prepared = {
        k: (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
        for k, rows in battery_rows(tok).items()
        if k in NEW
    }
    for seed, data in seeds.items():
        system = BACA6.load(a.out / f"{seed}.5M.mixed.pt")
        require(system.metadata()["fingerprint"] == data["arms"]["5M.mixed"]["fingerprint"], "Wrong ablation source")
        data["zero_added"] = ablate(system, tok, prepared, tests["fresh"])
    return dict(
        version="6.0",
        metrics=METRICS,
        updates=UPDATES,
        positions=POSITIONS,
        story_pool=digest(text),
        held=held,
        results={n: summarize(seeds.values(), n) for n in ("prior", *NAMES)},
        paired={arm: comparison(seeds.values(), arm) for arm in ARMS},
        seeds=seeds,
    )


if __name__ == "__main__":
    a = args(report=True)
    record = report(a)
    with a.dest.open("x") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
    for name, result in record["results"].items():
        print(name, result)
    print(record["paired"])
