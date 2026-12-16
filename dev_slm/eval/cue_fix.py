"""Rebuild the seed-1701 scorecard for the corrected M10b and M11 50% continuations."""

import argparse
import json
from pathlib import Path

from dev_slm.eval.continuation import checked_record
from dev_slm.eval.m11 import paired_scores
from dev_slm.eval.m11_sweep import compact_scores, fixed_counts, paths, verify_arm
from dev_slm.eval.memory_ablation import summary


def compare_cue_versions(new, old):
    """Only the wording intervention may change procedural exposure across versions."""
    if new["protocol"] != old["protocol"]:
        raise ValueError("Different evaluation protocols")
    a, b = new["training"], old["training"]
    for key in ("plan_sha256", "source_sha256", "total_tokens_seen", "inference_params", "initial_val_loss"):
        if a[key] != b[key]:
            raise ValueError(f"Unmatched {key}")
    # Early M10b predates the optional refiner and recorded neither default.
    if a["config"] != {"wm_rounds": 0, "wm_exchange": True, **b["config"]}:
        raise ValueError("Different training configuration")
    current, previous = dict(a["curriculum"]), dict(b["curriculum"])
    if current.pop("cue_version", None) != 2 or previous.pop("cue_version", 1) != 1:
        raise ValueError("Expected corrected and original generators")
    if current.pop("exposure_sha256") == previous.pop("exposure_sha256") or current != previous:
        raise ValueError("Expected changed prompts with matching evidence and counts")
    return compact_scores(summary(new["rows"], old["rows"], 42))


def read_comparison(rows):
    """Use the logged initial answer, before any optional bridge search or verification."""
    direct = [dict(row, correct=row["direct_correct"]) for row in rows]
    return dict(
        total_calls=sum(row["calls"] for row in rows),
        verifications=sum(row["verified"] for row in rows),
        first_vs_final=compact_scores(summary(direct, rows, 42)),
    )


def collect(root):
    arms = {}
    records = {}
    for arm in ("p0", "p50"):
        run, log, diag_path = paths(root, arm)
        old = checked_record(log, run)
        verify_arm(arm, old, json.loads(diag_path.read_text(encoding="utf8")))
        evaluation = root / f"{arm}-eval"
        record = checked_record(evaluation / "candidate.json", root / arm)
        diag = json.loads((evaluation / "diagnostics.json").read_text(encoding="utf8"))
        verify_arm(arm, record, diag)
        records[arm] = record
        fact = json.loads((root / f"keys{arm[1:]}.json").read_text(encoding="utf8"))
        if fact["checkpoint"] != record["checkpoint"] or fact["tokenizer"] != record["protocol"]["tokenizer"]:
            raise ValueError("Stale fact-key evaluation")
        if (fact["worlds"], fact["seed"]) != (128, 84624) or set(fact["scores"]) != {
            "one",
            "one_joint",
            "two",
            "balanced",
            "time",
            "cube_time",
            "cube_opp",
        }:
            raise ValueError("Unexpected fact-key protocol")
        training = record["training"]
        arms[arm] = dict(
            checkpoint=record["checkpoint"],
            original_checkpoint=old["checkpoint"],
            parameters=training["inference_params"],
            validation_loss=training["val_loss"],
            peak_gb=training["peak_vram_gb"],
            train_seconds=training["elapsed_seconds"],
            passed_rungs=record["passed_rungs"],
            vs_original_same_model=compare_cue_versions(record, old),
            reads=read_comparison(record["rows"]),
            fixed=fixed_counts(diag["intact"]),
            fact_keys=fact["scores"],
        )
        if arm == "p50":
            arms[arm]["branch_disabled"] = fixed_counts(diag["ablated"])
    base = records["p0"]["training"]
    return dict(
        seed=1701,
        steps=512,
        targets_per_arm=base["total_tokens_seen"],
        source_sha256=base["source_sha256"],
        plan_sha256=base["plan_sha256"],
        curriculum=base["curriculum"],
        fact_worlds=128,
        fact_seed=84624,
        arms=arms,
        corrected_p50_vs_p0=compact_scores(paired_scores(records["p50"], records["p0"])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/m11_cuefix_1701"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.root)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
