"""Rebuild the M11 comparison from the pilot, M10b logs and the eight new runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dev_slm.eval.continuation import checked_record
from dev_slm.eval.m11 import paired_scores

ARMS = {
    "p0": (0, "dynamic"),
    "p25": (25, "dynamic"),
    "p50": (50, "dynamic"),
    "p75": (75, "dynamic"),
    "p100": (100, "dynamic"),
    "static": (50, "static"),
    "quad": (50, "quad"),
    "dense": (50, "dense"),
    "small0": (0, "dynamic"),
    "small50": (50, "dynamic"),
}


def paths(root, arm):
    runs = root.parent
    if arm == "p0":
        return (
            runs / "m10b_10m_v8k_cue_diverse_bound",
            runs / "m10b_comparison/cue_div_bound.json",
            runs / "m11b_reference_s1701/diagnostics.json",
        )
    if arm == "p50":
        run, evaluation = runs / "m11b_10m_v8k_s1701", runs / "m11b_eval_s1701"
    else:
        run, evaluation = root / arm, root / f"{arm}-eval"
    return run, evaluation / "candidate.json", evaluation / "diagnostics.json"


def verify_arm(arm, record, diag):
    """Reject swapped conditions and stale diagnostics, even when the trial budget matches."""
    training = record["training"]
    cfg = training["config"]
    small = arm.startswith("small")
    capacity, mode = ARMS[arm]
    if (cfg.get("scn_percent", 0), cfg.get("scn_mode", "dynamic")) != (capacity, mode):
        raise ValueError(f"{arm}: wrong capacity or mode")
    if cfg["tier"] != ("M11-2M-V8K" if small else "M3-10M-V8K") or bool(cfg["init_from_checkpoint"]) == small:
        raise ValueError(f"{arm}: wrong tier or initialization")
    if capacity and cfg["scn_lr_mult"] != (1 if small else 10):
        raise ValueError(f"{arm}: unexpected branch learning rate")
    if cfg["seed"] != 1701 or cfg["total_steps"] != 512 or training["total_tokens_seen"] != 1572864:
        raise ValueError(f"{arm}: unexpected seed or budget")
    if record["checkpoint"] != diag["checkpoint"] or record["protocol"]["tokenizer"] != diag["tokenizer"]:
        raise ValueError(f"{arm}: stale diagnostics")
    if cfg != diag["config"] or bool(capacity) != ("ablated" in diag):
        raise ValueError(f"{arm}: wrong diagnostic condition")


def fixed_counts(run):
    cues, links = run["cue_switching"], run["link_switching"]
    if len(cues) != 6 or any(r["pairs"] != 32 for r in cues.values()):
        raise ValueError("Incomplete cue evaluation")
    if len(links) != 4 or any(r["groups"] != 16 for r in links.values()):
        raise ValueError("Incomplete link evaluation")
    return dict(
        complete_pairs={name: row["complete_cue_pairs_full"] for name, row in cues.items()},
        derived_correct={name: row["derived_correct"] for name, row in cues.items()},
        complete_groups={name: row["complete_groups"] for name, row in links.items()},
    )


def compact_scores(scores):
    return {
        name: {k: row[k] for k in ("correct", "trials", "wins", "losses", "delta_pp", "ci95_pp")}
        for name, row in (*scores["all_53"].items(), ("isolated", scores["isolated_48"]["combined"]))
    }


def collect(root):
    result, records = {}, {}
    for arm in ARMS:
        run, log, diagnostics = paths(root, arm)
        record = records[arm] = checked_record(log, run)
        diag = json.loads(diagnostics.read_text(encoding="utf8"))
        verify_arm(arm, record, diag)
        training = record["training"]
        reference = "small0" if arm.startswith("small") else "p0"
        scores = paired_scores(record, records[reference])
        item = result[arm] = dict(
            checkpoint=record["checkpoint"],
            parameters=training["inference_params"],
            validation_loss=training["val_loss"],
            train_seconds=training["elapsed_seconds"],
            peak_gb=training["peak_vram_gb"],
            passed_rungs=record["passed_rungs"],
            reference=reference,
            mode_b=compact_scores(scores),
            intact=fixed_counts(diag["intact"]),
        )
        if arm == reference:
            item.update(
                source_sha256=training["source_sha256"],
                plan_sha256=training["plan_sha256"],
                exposure_sha256=training["curriculum"]["exposure_sha256"],
                packing_sha256=training["curriculum"]["packing_sha256"],
            )
        else:
            item["ablated"] = fixed_counts(diag["ablated"])
            item["cue_loops"] = diag["intact"]["cue_switching_by_loop"]
        if arm in ("dense", "static") and item["parameters"] != result["p50"]["parameters"]:
            raise ValueError(f"{arm}: expected the same parameter count as mixed 50%")
    controls = {
        name: compact_scores(paired_scores(records["p50"], records[name])) for name in ("static", "dense", "quad")
    }
    return dict(seed=1701, steps=512, targets_per_arm=1572864, arms=result, p50_vs_controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/m11_sweep_1701"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.root)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
