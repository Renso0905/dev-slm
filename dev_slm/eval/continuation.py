"""Paired Stage 3 evaluation. The number of updates is fixed before any benchmark read."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from dev_slm.architecture import build_reader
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


def evaluate(name, run, output, device):
    sys.dont_write_bytecode = True
    from entailment_lab import entailment

    ckpt = run / "checkpoint_final.pt"
    keys = run / "episodic_keys.npz"
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    model, data = load_checkpoint_model(ckpt, device=device)
    store = TokenIdEpisodicStore.load(STORE, keys_path=keys)
    if not len(store) or store.num_dense_keys != len(store):
        raise ValueError("Missing matching keys")
    reader = build_reader(model, tok, device=device, eval_loops=8, episodic_store=store, policy="m4_m7", max_calls=4)
    suite = entailment.build_entailment_suite(seed=42, trials_per_edge=3)
    adapter = PairedAdapter(reader, suite_name="entailment", suite=suite, num_shots=4, include_premises=False)
    report = entailment.evaluate_entailment(adapter, suite, agent_name=name)
    rows = adapter.episode_outcomes
    if len(rows) != 1452 or abs(sum(r["correct"] for r in rows) / len(rows) - report.overall_trial_accuracy) > 1e-9:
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
            store=sha(STORE / "episodic_store.json"),
        ),
    )
    (output / f"{name}.json").write_text(json.dumps(record), encoding="utf8")
    print(name, report.overall_trial_accuracy, flush=True)


def compare_runs(records):
    before = records["before"]
    for key, record in records.items():
        if record["name"] != key or record["protocol"] != before["protocol"]:
            raise ValueError("Different evaluation protocols")
        if key != "before" and record["training"]["source_sha256"] != before["checkpoint"]:
            raise ValueError("Different source checkpoint")
    control = records["control"]["training"]
    treatment = records["integrated"]["training"]
    for field in ("plan_sha256", "total_tokens_seen", "inference_params"):
        if treatment[field] != control[field]:
            raise ValueError(f"Unmatched training {field}")
    for field in ("batch_size", "total_steps", "seed", "lr", "prefix", "history", "target"):
        if treatment["config"][field] != control["config"][field]:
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
        )
        for mode in ("recursive", "direct"):

            def scores(arm, mode=mode):
                raw = records[arm]["rows"]
                return raw if mode == "recursive" else [dict(r, correct=r["direct_correct"]) for r in raw]

            comparisons = {"vs_before": summary(scores(key), scores("before"), 42)}
            if key == "integrated":
                comparisons["vs_control"] = summary(scores(key), scores("control"), 42)
            results[key][mode] = comparisons
            print(key, mode, {k: x["correct"] for k, x in comparisons["vs_before"]["all_53"].items()})
    return dict(protocol=before["protocol"], results=results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=[*RUNS, "all", "compare"], default="all")
    ap.add_argument("--output", type=Path, default=Path("runs/stage3_comparison"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, run in RUNS.items():
        if args.arm in ("all", name):
            evaluate(name, run, args.output, args.device)
    if args.arm in ("all", "compare"):
        records = {k: json.loads((args.output / f"{k}.json").read_text(encoding="utf8")) for k in RUNS}
        (args.output / "summary.json").write_text(json.dumps(compare_runs(records), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
