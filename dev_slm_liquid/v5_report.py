"""Validate local measurements and apply the v5.5 joint gate. No promotion side effects."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

import torch

from .bundle_v49 import SEEDS
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .supplied import load
from .v5_memory import N
from .v5_methods import RECIPES
from .v5_reader import DEPTHS, PANELS, STARTS
from .v5_train import BATCH, LIMIT, LR, ROWS, STEPS, data

CONTROL = "outer32"
COMBINED = ("vs_top", "nsr_soft", "mona_soft")
FOLLOWUP = ("rho", "depth", "rho_depth")
MODES = ("4", "route")
MEMORY = dict(
    revision=N,
    retention=N,
    separation=N,
    immediate=N,
    old_and_new=N,
    identical=2 * N,
    routed=2 * N,
    capacity=256,
    survivor=16,
    new=16,
    noise=N,
    recover=N,
    reverse_order=N,
    reverse_twice=N,
    repeat=N,
)
SAFETY = dict(rebind=N, multiword=12, missing_owner=N, missing_item=N)
QUERIES = (*PANELS, "single")


def read(path):
    return json.loads(path.read_text())


def counts(values, limits):
    if values.keys() != limits.keys() or any(type(v) is not int or not 0 <= v <= limits[k] for k, v in values.items()):
        raise ValueError("Unexpected probe counts")
    return values


def valid_positive(*values):
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Missing or invalid measurement")


def check_reader(result, mode):
    hits = result["passed"]
    elapsed = result["seconds"]
    if set(hits) != set(QUERIES) or elapsed.keys() != hits.keys():
        raise ValueError("Wrong question set")
    for ids in hits.values():
        if ids != sorted(set(ids)) or any(type(i) is not int or not 0 <= i < N for i in ids):
            raise ValueError("Invalid or repeated world")
    valid_positive(*elapsed.values())
    histogram = result["passes"]
    expected = {"4": 8 * N} if mode == "4" else {"2": 2 * N, "3": 4 * N, "4": 2 * N}
    if histogram != expected:
        raise ValueError("Unexpected actual pass counts")
    return dict(
        correct={k: len(v) for k, v in hits.items()},
        safety=counts(result["safety"], SAFETY),
        seconds=round(sum(elapsed.values()), 5),
        passes=histogram,
    )


def check_run(row, name, seed, phase, parent, streams):
    recipe = RECIPES[name]
    if row.get("depth_seed") != (seed + 202 if recipe.depth else None):
        raise ValueError("Unmatched depth initialization")
    if (
        (row["arm"], row["seed"], row["phase"], row["initial"], row["recipe"])
        != (name, seed, phase, parent, asdict(recipe))
        or (row["stream"], row["holdout"]) != streams
        or row["fingerprint"] == parent
    ):
        raise ValueError("Mismatched source or protocol")
    t, h = row["training"], row["held"]
    if (t["steps"], t["positions"], h["tokens"]) != (STEPS, ROWS * WIDTH, HOLDOUT * WIDTH):
        raise ValueError("Token budget mismatch")
    if (t["order"] == digest(torch.arange(ROWS))) == recipe.order:
        raise ValueError("Unexpected order")
    valid_positive(t["seconds"], t["peak_bytes"], h["nll"])
    ref = t["reference_seconds"]
    if not 0 <= ref <= t["seconds"] or bool(ref) != (recipe.order or recipe.rho):
        raise ValueError("Incorrect reference cost")
    neural = 2009665 + 8192 * recipe.depth
    extra = 16384 * int(recipe.auxiliary != "none")
    total = neural + 446618 + extra
    if total > LIMIT or t["entries"] != dict(neural=neural, tables=446618, auxiliary=extra, total=total):
        raise ValueError("Parameter budget mismatch")
    return dict(
        nll=h["nll"],
        seconds=t["seconds"],
        reference_seconds=ref,
        peak_bytes=t["peak_bytes"],
        entries=total,
        order=t["order"],
        fingerprint=row["fingerprint"],
    )


def collect(folder, name, seed, phase, parent, streams):
    here = folder / str(seed)
    item = (
        dict(fingerprint=parent)
        if name == "frozen"
        else check_run(read(here / f"{name}.json"), name, seed, phase, parent, streams)
    )
    battery = read(here / f"{name}.memory.json")
    reader = read(here / f"{name}.reader.json")
    if (reader["phase"], reader["start"], reader["n"]) != (phase, STARTS[phase], N) or any(
        d["fingerprint"] != item["fingerprint"] for d in (reader, battery)
    ):
        raise ValueError("Unmatched reader")
    item["memory"] = counts(battery["checks"], MEMORY)
    item["modes"] = {k: check_reader(reader["results"][k], k) for k in MODES}
    return item


def sweep(folder, rows):
    results = {}
    for name in (CONTROL, "depth"):
        results[name] = []
        for seed, row in zip(SEEDS, rows[name], strict=True):
            panel = read(folder / str(seed) / f"{name}.sweep.json")
            if (panel["fingerprint"], panel["n"], panel["start"]) != (row["fingerprint"], 8, 52000):
                raise ValueError("Unmatched depth sweep")
            scores = panel["scores"]
            for policy in (*map(str, DEPTHS), "route", "halt"):
                item = scores[policy]
                counts(item["correct"], dict.fromkeys(QUERIES, 8))
                valid_positive(item["seconds"])
                if sum(item["passes"].values()) != 64 or (policy.isdigit() and item["passes"] != {policy: 64}):
                    raise ValueError("Invalid sweep depths")
            results[name].append(scores)
    return results


def total(row, mode):
    return sum(row["modes"][mode]["correct"][k] for k in PANELS)


def regressions(row, mode, base):
    current = row["modes"][mode]["safety"]
    original = base["modes"]["4"]["safety"]
    return [k for k in MEMORY if row["memory"][k] < base["memory"][k]] + [k for k in SAFETY if current[k] < original[k]]


def gate(candidate, mode, baseline, frozen):
    if not len(candidate) == len(baseline) == len(frozen) == len(SEEDS):
        raise ValueError("Incomplete seeds")
    changes = []
    failures = {}
    for seed, row, control, source in zip(SEEDS, candidate, baseline, frozen, strict=True):
        changes.append(total(row, mode) - total(control, "4"))
        losses = set(regressions(row, mode, control)) | set(regressions(row, mode, source))
        if losses:
            failures[seed] = sorted(losses)

    def ratio(fn):
        return median(fn(x, mode) for x in candidate) / median(fn(x, "4") for x in baseline)

    train = ratio(lambda r, m: r["seconds"])
    inference = ratio(lambda r, m: r["modes"][m]["seconds"])
    peak = ratio(lambda r, m: r["peak_bytes"])
    nll = mean(r["nll"] for r in candidate) / mean(r["nll"] for r in baseline)
    checks = dict(
        reasoning=min(changes) >= 0
        and sum(x > 0 for x in changes) >= 2
        and sum(changes) >= 0.02 * N * len(PANELS) * len(SEEDS),
        language=nll <= 1.01,
        memory=not failures,
        efficiency=min(train, inference, peak) <= 0.95 and max(train, inference) <= 1.05,
    )
    ratios = dict(train=train, inference=inference, peak=peak, nll=nll)
    return dict(
        eligible=all(checks.values()),
        checks=checks,
        changes=changes,
        regressions=failures,
        ratios={k: round(v, 5) for k, v in ratios.items()},
    )


def phase_report(folder, phase, names, streams):
    parents = read(Path("reports/bi_liquid_efficiency.json"))["parents"]
    rows = {
        name: [collect(folder, name, s, phase, parents[str(s)], streams) for s in SEEDS] for name in ("frozen", *names)
    }
    decisions = {
        f"{name}/{mode}": gate(rows[name], mode, rows[CONTROL], rows["frozen"])
        for name in names
        for mode in MODES
        if (name, mode) != (CONTROL, "4")
    }
    report = dict(train=streams[0], held=streams[1], start=STARTS[phase], runs=rows, decisions=decisions)
    if phase == "screen":
        report["sweep"] = sweep(folder, rows)
    return report


def compile_study(base, confirm, tokenizer, cache):
    tok = load(tokenizer)
    streams = {p: tuple(map(digest, data(tok, cache, p))) for p in STARTS}
    if len(set(streams["screen"] + streams["confirm"])) != 4:
        raise ValueError("Repeated streams")
    first = phase_report(base, "screen", tuple(RECIPES), streams["screen"])
    # The extra pairing was selected after seeing the screen. It cannot be promoted here.
    winners = [k for k, v in first["decisions"].items() if v["eligible"] and k.split("/")[0] != "rho_depth"]
    names = tuple(dict.fromkeys([CONTROL, *COMBINED, *FOLLOWUP, *(k.split("/")[0] for k in winners)]))
    second = phase_report(confirm, "confirm", names, streams["confirm"])
    retained = [key for key in winners if second["decisions"][key]["eligible"]]
    return dict(
        seeds=SEEDS,
        windows=ROWS,
        width=WIDTH,
        batch=BATCH,
        lr=LR,
        held_windows=HOLDOUT,
        memory_limits=MEMORY,
        safety_limits=SAFETY,
        worlds=N,
        recipes={k: asdict(v) for k, v in RECIPES.items()},
        exploratory_pair="rho_depth",
        screen=first,
        confirmation=second,
        retained=retained,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "base", "confirm", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    report = compile_study(args.base, args.confirm, args.tokenizer, args.cache)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print("Retained", report["retained"])
