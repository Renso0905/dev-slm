"""Paired Mode B evaluation of a frozen checkpoint. Run Python with -B for a read-only harness."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from dev_slm.data.leakage_filter import CROSS_SUITE_COOCCURRING_CHAIN_IDS
from dev_slm.eval.adapters import ModeBChoiceAdapter
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.tokenizer import DevelopmentalTokenizer


def compare(rows, baseline, seed):
    """Paired accuracy differences. Resample chains to keep repeated trials together."""
    if len(rows) != len(baseline) or not rows:
        raise ValueError("Expected nonempty paired trials")
    changes = Counter()
    counts = Counter()
    wins = losses = correct = 0
    for row, ref in zip(rows, baseline, strict=True):
        if row["trial"] != ref["trial"]:
            raise ValueError("Trial order or prompt changed")
        delta = row["correct"] - ref["correct"]
        correct += row["correct"]
        wins += delta > 0
        losses += delta < 0
        changes[row["chain_id"]] += delta
        counts[row["chain_id"]] += 1
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(counts), size=(5000, len(counts)))
    diff = np.array([changes[c] for c in counts])[draw].sum(1)
    total = np.array(list(counts.values()))[draw].sum(1)
    return dict(
        correct=correct,
        trials=len(rows),
        accuracy=correct / len(rows),
        chains=len(counts),
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / len(rows),
        ci95_pp=np.percentile(100 * diff / total, [2.5, 97.5]).tolist(),
    )


def summary(rows, baseline, seed):
    if len(rows) != len(baseline) or not rows:
        raise ValueError("Expected nonempty paired trials")
    result = {}
    for subset in ("all_53", "isolated_48"):
        for kind in ("mutual", "combinatorial", "combined", "hop2", "hop3"):
            selected = [
                i
                for i, r in enumerate(rows)
                if (subset == "all_53" or r["chain_id"] not in CROSS_SUITE_COOCCURRING_CHAIN_IDS)
                and kind in ("combined", r["kind"], f"hop{r['hop']}")
            ]
            if selected:
                result.setdefault(subset, {})[kind] = compare(
                    [rows[i] for i in selected], [baseline[i] for i in selected], seed
                )
    return result


class AuditAdapter(ModeBChoiceAdapter):
    """Collect metadata after the model has chosen. Never feed it back into retrieval."""

    def select_choice(self, episode):
        pred = super().select_choice(episode)
        row = self.episode_outcomes[-1]
        trial = (episode.prompt, episode.choices, episode.target_index, episode.chain_id, episode.item_id)
        remaining = self.backend.mem_k_tokens
        packed = []
        partial = False
        for record in self.backend.last_retrieved_episodes:
            size = len(self.backend.episodic_store.get(record["id"]).token_ids)
            if size > remaining:
                partial = remaining > 0
                remaining = 0
                break
            packed.append(record["id"])
            remaining -= size
        row.update(
            trial=hashlib.sha256(repr(trial).encode()).hexdigest(),
            kind=episode.entailment_kind,
            hop=episode.hop_distance,
            frame=episode.frame.value,
            prediction=pred,
            ids=packed,
            partial=partial,
            tokens=self.backend.mem_k_tokens - remaining,
            groups=self.backend.last_evidence_groups,
        )
        if len(self.episode_outcomes) % 250 == 0:
            print(len(self.episode_outcomes), "trials", flush=True)
        return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path("runs/m3_10m_v8k_stage2_100m"))
    ap.add_argument("--store", type=Path, default=Path("stores/dev100m_v3_v8k_stage2_store"))
    ap.add_argument("--tokenizer", type=Path, default=Path("shards/dev100m_v3_v8k_stage2/tokenizer.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=Path("runs/memory_ablation"))
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be positive")
    sys.dont_write_bytecode = True
    from entailment_lab import entailment

    ckpt = args.run / "checkpoint_final.pt"
    keys = args.run / "episodic_keys.npz"
    suite = entailment.build_entailment_suite(seed=args.seed, trials_per_edge=args.trials)
    tok = DevelopmentalTokenizer.load(args.tokenizer)
    model, _ = load_checkpoint_model(ckpt, device=args.device)
    store = TokenIdEpisodicStore.load(args.store, keys_path=keys)
    if not len(store) or store.num_dense_keys != len(store):
        raise ValueError("A complete frozen store and matching dense keys are required")
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=args.seed,
        trials_per_edge=args.trials,
        shots=4,
        loops=8,
        memory_tokens=96,
        include_premises=False,
        mode="B",
        device=args.device,
        torch=str(torch.__version__),
        episodes=len(store),
        run=args.run.name,
        inference_params=sum(p.numel() for p in model.inference_parameters()),
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ckpt, keys, args.tokenizer, args.store / "episodic_store.json")
        },
    )
    results = {}
    for variant in ("m3", "m4", "m4_m5", "m5_only"):
        print("Evaluating", variant, flush=True)
        options = dict(associative_retrieval=variant in ("m4", "m4_m5"), bind_evidence=variant in ("m5_only", "m4_m5"))
        backend = TorchSlmEvalBackend(model, tok, device=args.device, eval_loops=8, episodic_store=store, **options)
        adapter = AuditAdapter(backend, suite_name="entailment", suite=suite, num_shots=4, include_premises=False)
        start = perf_counter()
        official = entailment.evaluate_entailment(adapter, suite, agent_name=variant)
        rows = adapter.episode_outcomes
        elapsed = perf_counter() - start
        assert abs(official.overall_trial_accuracy - sum(r["correct"] for r in rows) / len(rows)) < 1e-8
        path = args.output / f"{variant}.json"
        path.write_text(
            json.dumps(
                dict(config=config, variant=variant, elapsed_s=elapsed, passed_rungs=official.passed_rungs, rows=rows)
            ),
            encoding="utf8",
        )
        print(variant, elapsed, official.overall_trial_accuracy, flush=True)
        if variant == "m3":
            baseline = rows
        if variant == "m4":
            graph_rows = rows
        scores = summary(rows, baseline, args.seed)
        results[variant] = dict(
            scores=scores,
            elapsed_s=elapsed,
            passed_rungs=official.passed_rungs,
            empty_reads=sum(not r["ids"] for r in rows),
            partial_reads=sum(r["partial"] for r in rows),
            joint_reads=sum(any(len(g) > 1 for g in r["groups"]) for r in rows),
            mean_tokens=np.mean([r["tokens"] for r in rows]),
            by_frame={r.rung.value: {f.value: a for f, a in r.accuracy_by_frame.items()} for r in official.rungs},
        )
        if variant == "m4_m5":
            if any(sorted(x["ids"]) != sorted(y["ids"]) for x, y in zip(rows, graph_rows, strict=True)):
                raise ValueError("M5 changed the M4 evidence set")
            results[variant]["vs_m4"] = summary(rows, graph_rows, args.seed)
        print(variant, {k: v["correct"] for k, v in scores["all_53"].items()})
        del adapter, backend
    (args.output / "summary.json").write_text(
        json.dumps(dict(config=config, results=results), indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
