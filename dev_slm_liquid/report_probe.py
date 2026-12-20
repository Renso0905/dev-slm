"""Check every v4.1.2 follow-up arm against the archived budget and original replay."""

import argparse
import json
from pathlib import Path

from dev_slm.train.development import digest

from .probe_v412 import ARMS, LARGE, SCREENS
from .study_v412 import PROBES, SEEDS, probe_rows


def expected_stream(arm):
    h = ""
    for step in range(400):
        kind = "facts" if step % 2 else "buttons"
        rows = probe_rows(arm, step // 2, kind)
        h = digest([h, step, kind, repr(rows)])
    return h


def check_run(group, name, seed, streams, prior):
    if set(group) != set(SCREENS):
        raise ValueError("Incomplete screens")
    stats = group["decisions"]["stats"]
    if any(v["stats"] != stats for v in group.values()):
        raise ValueError("Inconsistent evaluation fingerprints or schedules")
    if stats["arm"] != name or stats["seed"] != seed or stats["parameters"] != 1999359:
        raise ValueError("Unexpected identity or model size")
    if stats["stream"] != streams[name] or any(
        stats[k] != prior[k] for k in ("steps", "size", "loops", "counts", "tokenizer")
    ):
        raise ValueError("Unmatched stream or budget")
    d = group["decisions"]["result"]
    c = group["context"]["result"]
    t = group["detail"]["result"]
    p = group["paths"]["result"]
    if c["histories"] != 240 or t["histories"] != 240 or d["facts"]["worlds"] != 120:
        raise ValueError("Incomplete development battery")
    if any(c["answers"][k] != t["answers"][k] for k in ("immediate", "retention")) or any(
        t["routing"][k] != v for k, v in c["routing"].items()
    ):
        raise ValueError("Different return histories")
    facts = d["facts"]
    pairs = {k: [v["both"], v["changed"], v["valid_flips"]] for k, v in facts["pairs"].items()}
    for label, task in (("records", "competition"), ("query", "query")):
        if p["native"]["pairs"][label]["correct"] != pairs[task][0]:
            raise ValueError("Trace disagrees with free generation")
    for k, v in p["native"]["answers"].items():
        if [v["correct"], v["colors"]] != facts["correct_and_valid"][k]:
            raise ValueError("Trace answer type mismatch")
    if p["native"]["mass"][0] != p["cut"]["mass"][0]:
        raise ValueError("First pass cannot depend on prior joins")
    if name == "v412":
        old = prior["runs"][f"{seed}_v412"]
        replay = {
            "fingerprint": stats["fingerprint"],
            "decisions": d["held"]["decisions"],
            "familiar": d["familiar"]["decisions"],
            "pairs": pairs,
            "singles": facts["correct_and_valid"],
            "all_four": facts["all_four"],
        }
        if any(old[k] != v for k, v in replay.items()) or any(
            c["answers"][k] != old["retention"][label]
            for k, label in (
                ("immediate", "immediate"),
                ("native", "return_a"),
                ("retention", "retention"),
                ("forced_a", "forced_a"),
            )
        ):
            raise ValueError("Original v4.1.2 results did not reproduce")
    return dict(
        fingerprint=stats["fingerprint"],
        final_nll=stats["final_nll"],
        devices={
            k: dict(**d[k]["decisions"], overlap=d[k]["geometry"]["same_action"]["abs_cos"])
            for k in ("held", "novel", "familiar")
        },
        all_four=facts["all_four"],
        pairs=pairs,
        singles=facts["correct_and_valid"],
        path=p,
        routing=t["routing"],
        gap_quantiles=c["gap_quantiles"],
        memory={k: v["both"] for k, v in (c["answers"] | t["answers"]).items()},
    )


def combine(root, archive):
    prior = json.loads(archive.read_text())
    streams = {k: expected_stream(k) for k in PROBES}
    streams["v412"] = prior["streams"]["matched"]
    if len({streams[k] for k in ("mixed16", "mul16", "add16")}) != 1 or len(set(streams.values())) != 4:
        raise ValueError("Addressing and curriculum controls do not match")
    results = {}
    for seed in SEEDS:
        for name in ARMS:
            source = root / str(seed) / name
            group = {k: json.loads(source.with_suffix("." + k).read_text()) for k in SCREENS}
            results[f"{seed}_{name}"] = check_run(group, name, seed, streams, prior)
            if name in LARGE:
                extra = json.loads(source.with_suffix(".pairs").read_text())
                if extra["stats"] != group["decisions"]["stats"]:
                    raise ValueError("Different pair probe snapshot")
                counts = extra["result"]
                for kind, n in (("seen", 94), ("new", 20), ("long", 6)):
                    if counts[kind]["conflicts_n"] != 8 * n or counts[kind]["matching_n"] != 8 * n:
                        raise ValueError("Incomplete pair probe")
                results[f"{seed}_{name}"]["combinations"] = counts
    if len({x["fingerprint"] for x in results.values()}) != len(results):
        raise ValueError("Unexpected duplicate snapshot")
    return dict(
        protocol="baca-v412-followup-1",
        parameters=1999359,
        streams=streams,
        path_mass_order=["person", "item", "other_item", "color", "other_color"],
        trials_per_seed=dict(device_conflicts=192, device_matching=192, facts=120, memory=120, routing=240),
        **{
            k: prior[k]
            for k in ("counts", "counts_order", "steps", "size", "loops", "tokenizer", "pairs_order", "singles_order")
        },
        runs=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = combine(args.root, args.archive)
    with args.output.open("x", encoding="utf8") as f:
        f.write("{\n")
        for k, v in report.items():
            if k != "runs":
                f.write(f'  "{k}": ' + json.dumps(v, allow_nan=False) + ",\n")
        f.write('  "runs": {\n')
        f.write(
            ",\n".join(
                f'    "{k}": ' + json.dumps(v, allow_nan=False, separators=(",", ":"))
                for k, v in report["runs"].items()
            )
        )
        f.write("\n  }\n}\n")
    print(len(report["runs"]), "verified checkpoints", report["parameters"], "parameters")
