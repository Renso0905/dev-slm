"""Paired M6 vs M4+M5. No sessions, no training, no supplied premises."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.memory_ablation import AuditAdapter, summary
from dev_slm.eval.recursive_reader import RecursiveReader
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer


class TraceAdapter(AuditAdapter):
    def select_choice(self, episode):
        pred = super().select_choice(episode)
        self.episode_outcomes[-1]["trace"] = getattr(self.backend, "trace", [])
        return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("runs/m6"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    sys.dont_write_bytecode = True
    from entailment_lab import entailment

    run = Path("runs/m3_10m_v8k_stage2_100m")
    model, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=args.device)
    tok = DevelopmentalTokenizer.load("shards/dev100m_v3_v8k_stage2/tokenizer.json")
    store = TokenIdEpisodicStore.load("stores/dev100m_v3_v8k_stage2_store", keys_path=run / "episodic_keys.npz")
    if not len(store) or len(store) != store.num_dense_keys:
        raise ValueError("Missing frozen store or dense keys")
    suite = entailment.build_entailment_suite(seed=42, trials_per_edge=args.trials)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        run=run.name,
        device=args.device,
        trials_per_edge=args.trials,
        seed=42,
        shots=4,
        loops=8,
        include_premises=False,
        memory_tokens=96,
        max_calls=4,
        confidence_gap=2.0,
    )
    for name in ("m4_m5", "m6"):
        options = dict(episodic_store=store, device=args.device, eval_loops=8)
        if name == "m6":
            reader = RecursiveReader(model, tok, **options)
        else:
            reader = TorchSlmEvalBackend(model, tok, associative_retrieval=True, bind_evidence=True, **options)
        adapter = TraceAdapter(reader, suite_name="entailment", suite=suite, num_shots=4, include_premises=False)
        started = perf_counter()
        result = entailment.evaluate_entailment(adapter, suite, agent_name=name)
        elapsed = perf_counter() - started
        rows = adapter.episode_outcomes
        if name == "m4_m5":
            baseline = rows
        (args.output / f"{name}.json").write_text(json.dumps(rows), encoding="utf8")
        calls = Counter(max(1, len(r["trace"])) for r in rows)
        report[name] = dict(
            seconds=elapsed,
            call_histogram=dict(calls),
            passed_rungs=result.passed_rungs,
            verified=sum(r["trace"][-1]["action"] == "verify" for r in rows if r["trace"]),
            scores=summary(rows, baseline, 42),
        )
        print(name, result.overall_trial_accuracy, calls, flush=True)
        del adapter, reader
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
