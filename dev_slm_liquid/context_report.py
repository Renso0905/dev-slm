"""Join matched continuation scores. No model selection or promotion."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.eval.generalization import tensor_digest

from .bundle_v49 import SEEDS
from .context_attention import LONG, MODES
from .context_fit import ARMS
from .context_play import BATCH, CALIBRATE, STEPS, WIDTH, extended_stream, plays
from .context_probe import ALL_SPLITS, FAMILIES, GROUPS, SPLITS, N, validate
from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v5_report import MEMORY, counts, read, valid_positive
from .v5_train import LIMIT, data
from .wheel_probe import PANELS

METRICS = ("first", "pairs", "complete", "strict", "terminated")
PRIMARY = ("transfer", "attention", "long", "review")
MODES_ALL = (*ARMS, *MODES)


def pack(record):
    values = [record[k] for k in METRICS]
    first, pairs, groups, strict, terminated = values
    require(all(type(v) is int for v in values), "Invalid measurement")
    require(0 <= pairs <= N and pairs * 2 <= first <= N + pairs, "Inconsistent opposite answers")
    require(0 <= strict <= groups <= GROUPS and 4 * groups <= pairs <= 3 * GROUPS + groups, "Inconsistent rule success")
    require(strict * 8 <= terminated <= 2 * N, "Invalid termination count")
    if "depths" in record:
        hist = record["depths"]
        require(
            all(2 <= int(k) <= 12 and type(v) is int and v > 0 for k, v in hist.items())
            and sum(hist.values()) == 2 * N,
            "Invalid exit count",
        )
        values.append(hist)
    return values


def modes(arm):
    keys = {"4"}
    if arm in ARMS:
        keys.add("adaptive")
    if arm in PRIMARY:
        keys.update(("1", "2", "8", "suffix"))
        keys.update(("prior", "zero") if arm == "transfer" else ("uniform",))
    return keys


def check_streams(tok, seed):
    base = plays(tok, seed)
    signatures = {}
    for key, rows in base.items():
        signatures[key] = digest(rows[:STEPS]), digest(rows[STEPS:])
    shared, other = base.values()
    shape = (-1, 2, WIDTH // 5, 5)
    require(
        torch.equal(shared.view(shape)[..., :3], other.view(shape)[..., :3])
        and torch.equal(shared.view(shape).sort(1).values, other.view(shape).sort(1).values),
        "Unmatched observations",
    )
    for shuffled in (False, True):
        direct = extended_stream(tok, seed, review=False, shuffle=shuffled)
        mixed = extended_stream(tok, seed, review=True, shuffle=shuffled)
        require(
            torch.equal(direct.view(STEPS, 3, BATCH, WIDTH)[:, :2], mixed.view(STEPS, 3, BATCH, WIDTH)[:, :2]),
            "Changed non-rehearsal batches",
        )
        suffix = "_null" if shuffled else ""
        signatures["long" + suffix] = (digest(direct), None)
        signatures["review" + suffix] = (digest(mixed), None)
    return signatures


def collect(tok, out, seed, held):
    old = read(Path("reports/bi_liquid_wheels.json"))["seeds"][str(seed)]
    signatures = check_streams(tok, seed)
    reference = {}
    for part in ("reader", "final"):
        frozen = read(out / f"{seed}.{part}.json")
        require(frozen["parent"] == old["initial"], "Wrong reader")
        for key, p in frozen["results"].items():
            reference[key] = {m: pack(p[m]) for m in ("8", "zero_prompt")}
    require(set(reference) == {s + "_" + k for s in ALL_SPLITS for k in FAMILIES}, "Missing reader control")
    arms = {}
    for arm in MODES_ALL:
        fit = read(out / f"{seed}.{arm}.json")
        result = read(out / f"{seed}.{arm}.eval.json")
        require(
            fit["seed"] == seed
            and fit["arm"] == arm
            and result["fingerprint"] == fit["fingerprint"]
            and result["held"] == held,
            "Mismatched checkpoint",
        )
        valid_positive(fit["seconds"], fit["peak_bytes"], result["nll"], *fit["loss_by_64"])
        require(len(fit["loss_by_64"]) * 64 == (3 if arm in LONG else 1) * STEPS, "Wrong budget")
        row = {k: fit[k] for k in ("fingerprint", "stream", "start", "seconds", "peak_bytes")}
        row["nll"] = round(result["nll"], 6)
        row["entries"] = result["entries"]
        row["wheels"] = counts(result["wheels"], dict.fromkeys(PANELS, N))
        extra = 0
        if arm in ARMS:
            prior, key = ARMS[arm]
            parent = old["arms"]["base_" + prior]["fit"]
            require(
                fit["start"] == parent["fingerprint"] and fit["outside"] == parent["outside"], "Changed outer layers"
            )
            require(fit["calibration"] == signatures[key][1], "Wrong policy data")
            head = torch.load(out / f"{seed}.{arm}.stop.pt", map_location="cpu", weights_only=True)
            extra = sum(v.numel() for v in head.values())
            require(extra == 4641 and tensor_digest(head) == result["policy"], "Wrong policy")
            row.update(policy=result["policy"], calibration=fit["calibration"])
        else:
            key = arm if arm in LONG else ("null" if arm == "shuffled" else "coherent")
            require(fit["initial"] == old["initial"], "Wrong parent")
        require(
            signatures[key][0] == fit["stream"] and fit["entries"] + extra == result["entries"] <= LIMIT,
            "Unmatched stream or entries",
        )
        if arm == "transfer":
            row["bank"] = {k: counts(result["bank"][k], MEMORY) for k in ("protected", "exposed")}
        panels = result["panels"]
        splits = ALL_SPLITS if arm in LONG else SPLITS
        require(set(panels) == {s + "_" + k for s in splits for k in FAMILIES}, "Incomplete panel")
        require(all(set(panel) == modes(arm) for panel in panels.values()), "Missing intervention")
        row["panels"] = {k: {m: pack(p) for m, p in v.items()} for k, v in panels.items()}
        if arm in PRIMARY:
            require(not any(p["suffix"][1] for p in row["panels"].values()), "Query shortcut")
        if arm in ("attention", "long", "review"):
            adaptive = read(out / f"{seed}.{arm}.adaptive.json")
            head = torch.load(out / f"{seed}.{arm}.stop.pt", map_location="cpu", weights_only=True)
            require(
                tensor_digest(head) == adaptive["policy"] and adaptive["fingerprint"] == fit["fingerprint"],
                "Incorrect calibration",
            )
            require(
                adaptive["entries"] == result["entries"] + sum(v.numel() for v in head.values()) <= LIMIT,
                "Incorrect head budget",
            )
            row.update(policy=adaptive["policy"], entries=adaptive["entries"], calibration=signatures["coherent"][1])
            for family in FAMILIES:
                row["panels"][f"{splits[-1]}_{family}"]["adaptive"] = pack(adaptive["results"][family])
            trace = read(out / f"{seed}.{arm}.trace.json")
            require(trace["fingerprint"] == fit["fingerprint"], "Wrong intervention weights")
            for family in FAMILIES:
                item = trace["results"][family]
                require(item["pairs"] == panels[f"{splits[-1]}_{family}"]["4"]["pairs"], "Changed baseline")
                for comparison in ("both", "neither"):
                    counts(item[comparison], {"kept": N, "reversed": N})
                    require(sum(item[comparison].values()) <= item["pairs"], "Impossible intervention")
                if family == "exception":
                    require(0 <= item["exception_pairs"] <= min(GROUPS, item["pairs"]), "Impossible exceptions")
            row["trace"] = trace["results"]
        arms[arm] = row
    require(len({arms[a]["start"] for a in MODES if a != "uniform"}) == 1, "Different attention starts")
    return dict(reader=reference, arms=arms)


def eligible(full, controls):
    require(len(full) == len(SEEDS) and all(len(c) == len(full) for c in controls), "Missing seeds")
    gaps = [[a - b for a, b in zip(full, c, strict=True)] for c in controls]
    return all(10 * sum(d) >= len(SEEDS) * GROUPS and min(d) >= 0 and sum(x > 0 for x in d) >= 2 for d in gaps)


def summary(runs, arm, split, family):
    panel = split + "_" + family

    def metric(name, mode="4", i=2):
        return [r["arms"][name]["panels"][panel][mode][i] for r in runs]

    full = metric(arm)
    null = {"transfer": "null", "attention": "shuffled", "long": "long_null", "review": "review_null"}[arm]
    controls = {"null": metric(null), "reader": [r["reader"][panel]["zero_prompt"][2] for r in runs]}
    if arm == "transfer":
        controls.update(prior=metric(arm, "prior"), zero=metric(arm, "zero"))
    else:
        controls.update(disabled=metric(arm, "uniform"))
        if arm == "attention":
            controls.update(uniform=metric("uniform"))
    return dict(
        groups=full,
        strict=sum(metric(arm, i=3)),
        pairs=sum(metric(arm, i=1)),
        by_depth={d: sum(metric(arm, d)) for d in ("1", "2", "4", "8")},
        controls={k: sum(c) for k, c in controls.items()},
        passes=eligible(full, list(controls.values())),
    )


def diagnostics(runs, arm, split):
    panels = [r["arms"][arm]["panels"][split + "_" + k] for r in runs for k in FAMILIES]
    summary = dict(
        groups=sum(p["4"][2] for p in panels),
        strict=sum(p["4"][3] for p in panels),
        wheels=sum(sum(r["arms"][arm]["wheels"].values()) for r in runs),
        nll=round(sum(r["arms"][arm]["nll"] for r in runs) / len(runs), 5),
    )
    if arm in ARMS or arm in PRIMARY:
        spent = sum(sum(int(d) * n for d, n in p["adaptive"][-1].items()) for p in panels)
        summary.update(
            adaptive=sum(p["adaptive"][2] for p in panels), mean_depth=round(spent / (len(panels) * 2 * N), 4)
        )
    return summary


def report(tok, cache, out):
    prompts = validate(tok)
    held = digest(data(tok, cache, "confirm")[1])
    seeds = {s: collect(tok, out, s, held) for s in SEEDS}
    results = {}
    for arm in PRIMARY:
        splits = ALL_SPLITS if arm in LONG else SPLITS
        results[arm] = {s: {k: summary(list(seeds.values()), arm, s, k) for k in FAMILIES} for s in splits}
    return dict(
        prompts=prompts,
        final_diagnostics={
            a: diagnostics(list(seeds.values()), a, "final" if a in LONG else "audit") for a in MODES_ALL
        },
        long_positions=3 * STEPS * BATCH * (WIDTH - 1),
        groups_per_seed=GROUPS,
        metrics=[*METRICS, "optional exit histogram"],
        positions=STEPS * BATCH * (WIDTH - 1),
        calibration_positions=CALIBRATE * BATCH * (WIDTH - 1),
        held=held,
        results=results,
        seeds=seeds,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "out", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = report(load(a.tokenizer), a.cache, a.out)
    with a.dest.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    for arm, splits in result["results"].items():
        for split, families in splits.items():
            print(arm, split, {k: v["groups"] for k, v in families.items()})
