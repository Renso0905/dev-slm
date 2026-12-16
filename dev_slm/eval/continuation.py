"""Paired Stage 3, M8 and M9 evaluation. No training or journal access."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from dev_slm.architecture import build_reader
from dev_slm.eval.chain_split import filter_suite, split_sha256
from dev_slm.eval.memory_ablation import AuditAdapter, summary
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import SHARDS, SOURCE, STORE

RUNS = {
    "before": SOURCE,
    "control": Path("runs/m3_10m_v8k_stage3_control"),
    "integrated": Path("runs/m7_10m_v8k_stage3"),
}
M8_RUNS = {
    "before": SOURCE,
    "integrated": RUNS["integrated"],
    "ordered": Path("runs/m8_10m_v8k_ordered"),
    "shuffled": Path("runs/m8_10m_v8k_shuffled"),
}

M9_RUNS = {
    "before": SOURCE,
    "integrated": RUNS["integrated"],
    "roles": Path("runs/m9_10m_v8k_roles"),
    "bound": Path("runs/m9_10m_v8k_bound"),
}


class PairedAdapter(AuditAdapter):
    def select_choice(self, episode):
        prediction = super().select_choice(episode)
        trace = self.backend.trace
        # Compute diagnostics only after the reader returns. Never expose the target to a subcall.
        self.episode_outcomes[-1].update(
            direct_correct=int(trace[0]["prediction"] == episode.target_index),
            calls=len(trace),
            verified=trace[-1]["action"] == "verify",
        )
        return prediction


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(name, run, output, device, *, disable_read=False, chains="all"):
    """Mode B on all 53 held-out chains, or on one half of the fixed 2M split (see chain_split)."""
    sys.dont_write_bytecode = True
    from entailment_lab import entailment

    ckpt = run / "checkpoint_final.pt"
    keys = run / "episodic_keys.npz"
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    model, data = load_checkpoint_model(ckpt, device=device)
    if disable_read:
        if model.core.read_update is None:
            raise ValueError("Expected an M12 checkpoint for the branch-off evaluation")
        model.core.read_update = None
    store_dir = Path(data["summary"].get("config", {}).get("store_dir") or STORE)
    store = TokenIdEpisodicStore.load(store_dir, keys_path=keys)
    if not len(store) or store.num_dense_keys != len(store):
        raise ValueError("Missing matching keys")
    reader = build_reader(model, tok, device=device, eval_loops=8, episodic_store=store, policy="m4_m7", max_calls=4)
    suite = filter_suite(entailment.build_entailment_suite(seed=42, trials_per_edge=3), chains)
    expected = sum(len(episodes) for episodes in suite.eval_rungs.values())
    adapter = PairedAdapter(reader, suite_name="entailment", suite=suite, num_shots=4, include_premises=False)
    report = entailment.evaluate_entailment(adapter, suite, agent_name=name)
    rows = adapter.episode_outcomes
    accuracy = sum(r["correct"] for r in rows) / max(1, len(rows))
    if (
        len(rows) != expected
        or (chains == "all" and expected != 1452)
        or abs(accuracy - report.overall_trial_accuracy) > 1e-9
    ):
        raise ValueError("Expected complete Mode B evaluation")
    training = (
        {
            k: v
            for k, v in data["summary"].items()
            if k
            in (
                "config",
                "initial_val_loss",
                "val_loss",
                "plan_sha256",
                "source_sha256",
                "stats",
                "total_tokens_seen",
                "peak_vram_gb",
                "elapsed_seconds",
                "inference_params",
                "curriculum",
            )
        }
        if name != "before"
        else {}
    )
    record = dict(
        name=name,
        run=run.name,
        checkpoint=sha(ckpt),
        dense_keys=sha(keys),
        training=training,
        passed_rungs=report.passed_rungs,
        rows=rows,
        protocol=dict(
            seed=42,
            device=device,
            loops=8,
            shots=4,
            mode="B",
            trials_per_edge=3,
            memory_tokens=96,
            max_calls=4,
            include_premises=False,
            sessions=False,
            tokenizer=sha(SHARDS / "tokenizer.json"),
            store=sha(store_dir / "episodic_store.json"),
        ),
    )
    if chains != "all":
        record["protocol"].update(chains=chains, chain_split=split_sha256())
    if disable_read:
        record["protocol"]["read_update_disabled"] = True
        record["active_parameters"] = sum(p.numel() for p in model.inference_parameters())
    (output / f"{name}.json").write_text(json.dumps(record), encoding="utf8")
    print(name, report.overall_trial_accuracy, flush=True)


def check_curriculum(records):
    """Reject a spurious order comparison when token or memory contents differ."""
    a, b = (records[name]["training"]["curriculum"] for name in ("ordered", "shuffled"))
    if a["mode"] != "ordered" or b["mode"] != "shuffled" or a["order_sha256"] == b["order_sha256"]:
        raise ValueError("Expected distinct ordered and shuffled schedules")
    if not a["batches"] or any(a[k] != b[k] for k in ("exposure_sha256", "batches", "rows")):
        raise ValueError("Unmatched M8 exposure")


def check_binding(records):
    """Require identical scored text, prefix, memory token bags and distinct link information."""
    a, b = (records[name]["training"]["curriculum"] for name in ("bound", "roles"))
    if a["mode"] != "bound" or b["mode"] != "roles" or a["packing_sha256"] == b["packing_sha256"]:
        raise ValueError("Expected intact and unpaired memory")
    if not a["batches"] or any(a[k] != b[k] for k in ("exposure_sha256", "batches", "rows", "prefix", "target")):
        raise ValueError("Unmatched M9 exposure")
    cfg = records["bound"]["training"]["config"]
    ordinary_targets = cfg["batch_size"] * cfg["target"] * a["batches"]
    rows = sum(a["rows"].get(k, 0) for k in ("1_link", "2_link"))
    if a["batches"] * 2 != cfg["total_steps"] or rows * a["target"] != ordinary_targets:
        raise ValueError("Incomplete M9 training")


def compare_runs(records):
    before = records["before"]
    m8 = "ordered" in records
    m9 = "bound" in records
    if m8:
        check_curriculum(records)
    if m9:
        check_binding(records)
    reference_name = "integrated" if m8 or m9 else "control"
    reference = records[reference_name]["training"]
    for key, record in records.items():
        if record["name"] != key or record["protocol"] != before["protocol"]:
            raise ValueError("Different evaluation protocols")
        if key != "before" and record["training"]["source_sha256"] != before["checkpoint"]:
            raise ValueError("Different source checkpoint")
        if key in ("before", reference_name):
            continue
        treatment = record["training"]
        for field in ("plan_sha256", "total_tokens_seen", "inference_params"):
            if treatment[field] != reference[field]:
                raise ValueError(f"Unmatched training {field}")
        for field in ("batch_size", "total_steps", "seed", "lr", "prefix", "history", "target"):
            if treatment["config"][field] != reference["config"][field]:
                raise ValueError(f"Unmatched config {field}")
    results = {}
    for key, record in records.items():
        rows = record["rows"]
        results[key] = dict(
            run=record["run"],
            checkpoint=record["checkpoint"],
            dense_keys=record["dense_keys"],
            training=record["training"],
            passed_rungs=record["passed_rungs"],
            calls=dict(Counter(r["calls"] for r in rows)),
            verified=sum(r["verified"] for r in rows),
            frames={
                frame: dict(
                    correct=sum(r["correct"] for r in rows if r["frame"] == frame),
                    trials=sum(r["frame"] == frame for r in rows),
                )
                for frame in sorted({r["frame"] for r in rows})
            },
        )
        for mode in ("recursive", "direct"):

            def scores(arm, mode=mode):
                raw = records[arm]["rows"]
                return raw if mode == "recursive" else [dict(r, correct=r["direct_correct"]) for r in raw]

            comparisons = {"vs_before": summary(scores(key), scores("before"), 42)}
            if m8 and key in ("ordered", "shuffled"):
                comparisons["vs_ordinary"] = summary(scores(key), scores("integrated"), 42)
                if key == "ordered":
                    comparisons["vs_shuffled"] = summary(scores(key), scores("shuffled"), 42)
            elif m9 and key in ("bound", "roles"):
                comparisons["vs_ordinary"] = summary(scores(key), scores("integrated"), 42)
                if key == "bound":
                    comparisons["vs_roles"] = summary(scores(key), scores("roles"), 42)
            elif reference_name == "control" and key == "integrated":
                comparisons["vs_control"] = summary(scores(key), scores("control"), 42)
            results[key][mode] = comparisons
            print(key, mode, {k: x["correct"] for k, x in comparisons["vs_before"]["all_53"].items()})
    return dict(protocol=before["protocol"], results=results)


def checked_record(path, run):
    """Verify M9 provenance, including any reused Stage 2 and ordinary continuation logs."""
    record = json.loads(path.read_text(encoding="utf8"))
    if record["run"] != run.name or record["checkpoint"] != sha(run / "checkpoint_final.pt"):
        raise ValueError("Checkpoint mismatch")
    if record["dense_keys"] != sha(run / "episodic_keys.npz"):
        raise ValueError("Dense key mismatch")
    rows = record["rows"]
    if len(rows) != 1452 or len({r["trial"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated Mode B log")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=[*RUNS, "ordered", "shuffled", "bound", "roles", "all", "compare"], default="all")
    experiment = ap.add_mutually_exclusive_group()
    experiment.add_argument("--m8", action="store_true", help="Compare ordered and shuffled curricula")
    experiment.add_argument("--m9", action="store_true", help="Compare intact and unpaired memory")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    runs = M9_RUNS if args.m9 else M8_RUNS if args.m8 else RUNS
    if args.arm not in {*runs, "all", "compare"}:
        ap.error("Arm does not match experiment")
    if args.output is None:
        name = "m9" if args.m9 else "m8" if args.m8 else "stage3"
        args.output = Path(f"runs/{name}_comparison")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        if args.arm in ("all", name):
            evaluate(name, run, args.output, args.device)
    if args.arm in ("all", "compare"):
        records = {}
        for key, run in runs.items():
            path = args.output / f"{key}.json"
            records[key] = checked_record(path, run) if args.m9 else json.loads(path.read_text(encoding="utf8"))
        (args.output / "summary.json").write_text(json.dumps(compare_runs(records), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
