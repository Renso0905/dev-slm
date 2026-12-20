"""Validate frozen balance replays and quantify overlap with the exact starting groups."""

import json
from pathlib import Path
from statistics import mean

from .balance_probe import PANELS
from .balance_train import ARMS, args, start, stories, streams
from .bundle_v49 import SEEDS
from .context_play import STEPS
from .context_probe import GROUPS, N
from .context_report import METRICS, pack
from .format_probe import FORMATS
from .interaction_train import POSITIONS
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .pass_report import require
from .supplied import load
from .v5_memory import N as MEMORY_PAIRS
from .v5_report import MEMORY, counts, read, valid_positive
from .wheel_probe import PANELS as WHEELS

SUBSETS = ("confirm", "audit")
LIVE = dict(stable=MEMORY_PAIRS, changed=MEMORY_PAIRS, stable_blank=0, changed_blank=0)


def validate_vector(v):
    require(len(v) == len(METRICS) and pack(dict(zip(METRICS, v, strict=True))) == v, "Invalid panel")


def joint(row, names, metric="solved"):
    shared = set(range(GROUPS))
    for name in names:
        panel = row["panels"][name]
        ids = panel[metric]
        require(
            ids == sorted(set(ids))
            and set(ids) <= set(range(GROUPS))
            and len(ids) == panel["4"][2 if metric == "solved" else 3],
            "Inconsistent group identity",
        )
        require(set(panel["exact"]) <= set(panel["solved"]), "Strict success without first token")
        shared.intersection_update(ids)
    return shared


def check_row(row):
    require(set(row["panels"]) == set(FORMATS) | set(PANELS["fresh"]), "Incomplete reasoning panel")
    for key, v in row["panels"].items():
        validate_vector(v["4"])
        if any(key in names for names in PANELS.values()):
            for mode in ("suffix", "uniform"):
                validate_vector(v[mode])
            require(v["suffix"][1] == 0, "Query shortcut")
        for metric in ("solved", "exact"):
            joint(row, [key], metric)
    for subset in SUBSETS:
        valid_positive(row["language"][subset]["nll"], row["language"][subset]["rotated_nll"])
        require(0 <= row["language"][subset]["rotated_correct"] <= HOLDOUT * WIDTH, "Impossible rotated hits")
        hits = row["language"][subset]["correct"]
        require(type(hits) is int and 0 <= hits <= HOLDOUT * WIDTH, "Impossible story hits")
    counts(row["wheels"], dict.fromkeys(WHEELS, N))


def collect(a, tok, text, held, seed):
    baseline = read(a.out / f"{seed}.baseline.json")
    old = read(Path("reports/bi_liquid_formats.json"))["seeds"][str(seed)]
    require(baseline["parent"] == old["parent"], "Unexpected memory weights")
    counts(baseline["bank"], MEMORY)
    require(set(baseline["reader"]) == set(PANELS["fresh"]), "Incomplete fresh reader controls")
    for name in PANELS["repeat"]:
        baseline["reader"][name] = old["reader"][name]
    for controls in baseline["reader"].values():
        require(set(controls) == {"8", "zero_prompt"}, "Missing reader mode")
        for v in controls.values():
            validate_vector(v)
    raw = streams(tok, seed, text)
    _, entries, _ = start(a, seed)
    arms = {}
    for name in ("prior", *ARMS):
        replay = read(a.out / f"{seed}.{name}.eval.json")
        row = replay["row"]
        require(
            (replay["seed"], replay["arm"], replay["held"], row["entries"]) == (seed, name, held, entries),
            "Mismatched replay",
        )
        check_row(row)
        if name == "prior":
            pin = old["arms"]["mixed"]
            require(
                row["fingerprint"] == pin["fingerprint"]
                and row["wheels"] == pin["wheels"]
                and row["language"]["confirm"]["nll"] == pin["nll"],
                "Changed prior",
            )
            for key, p in pin["panels"].items():
                require(all(row["panels"][key][k] == p[k] for k in ("4", "solved")), "Changed reference groups")
        else:
            fit = read(a.out / f"{seed}.{name}.json")
            require(
                row["stream"] == digest(raw[name])
                and fit["start"] == arms["prior"]["fingerprint"]
                and fit["parent"] == baseline["parent"]
                and len(fit["loss_by_64"]) * 64 == STEPS
                and all(
                    fit[k] == row[k]
                    for k in ("fingerprint", "stream", "before", "after", "entries", "seconds", "peak_bytes")
                ),
                "Training record drift",
            )
            valid_positive(row["seconds"], row["peak_bytes"], *fit["loss_by_64"])
            for when in ("before", "after"):
                counts(row[when], dict.fromkeys(LIVE, MEMORY_PAIRS))
        arms[name] = row
    return dict(**baseline, arms=arms)


def compare(runs, arm):
    pairs = [(s["arms"]["prior"], s["arms"][arm]) for s in runs]

    def wheels(row):
        return sum(row["wheels"].values())

    result = dict(
        wheels=sum(wheels(r) for _, r in pairs),
        groups={k: sum(r["panels"][k]["4"][2] for _, r in pairs) for k in pairs[0][1]["panels"]},
    )
    language = {}
    for subset in SUBSETS:
        measures = [r["language"][subset] for _, r in pairs]
        language[subset] = dict(
            nll=round(mean(v["nll"] for v in measures), 6),
            correct=sum(v["correct"] for v in measures),
            rotated_nll=round(mean(v["rotated_nll"] for v in measures), 6),
            rotated_correct=sum(v["rotated_correct"] for v in measures),
        )
    result["language"] = language
    reasoning = {}
    for series, names in PANELS.items():
        base = [joint(p, names) for p, _ in pairs]
        solved = [joint(r, names) for _, r in pairs]
        reasoning[series] = dict(
            groups=[len(s) for s in solved],
            strict=sum(len(joint(r, names, "exact")) for _, r in pairs),
            retained=[len(a & b) for a, b in zip(base, solved, strict=True)],
            uniform_groups=sum(r["panels"][k]["uniform"][2] for _, r in pairs for k in names),
        )
    result["reasoning"] = reasoning
    if arm != "prior":
        gates = dict(
            language=all(r["language"][k]["nll"] < p["language"][k]["nll"] for p, r in pairs for k in SUBSETS),
            reasoning=all(
                sum(reasoning[k]["groups"]) >= sum(len(joint(p, names)) for p, _ in pairs)
                for k, names in PANELS.items()
            ),
            wheels=100 * result["wheels"] >= 95 * sum(wheels(p) for p, _ in pairs),
            memory=all(r["before"] == r["after"] == LIVE for _, r in pairs) and all(s["bank"] == MEMORY for s in runs),
        )
        result.update(gates=gates, passes=all(gates.values()))
    return result


def report(a):
    tok = load(a.tokenizer)
    text, tests = stories(tok, a.cache)
    held = {k: digest(v) for k, v in tests.items()}
    seeds = {seed: collect(a, tok, text, held, seed) for seed in SEEDS}
    results = {name: compare(list(seeds.values()), name) for name in ("prior", *ARMS)}
    return dict(
        positions=POSITIONS,
        story_pool=digest(text),
        held=held,
        story_positions_per_seed=HOLDOUT * WIDTH,
        metrics=METRICS,
        results=results,
        seeds=seeds,
    )


if __name__ == "__main__":
    a = args(evaluation=True)
    result = report(a)
    with a.dest.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    for arm, row in result["results"].items():
        print(arm, row["language"], row["wheels"], row["reasoning"], row.get("gates"))
