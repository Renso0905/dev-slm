"""Full 5-pillar zero-adapt (R8 / R12 / R8_nomem) + teach_lora entailment-lab evaluator."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from dev_slm.architecture import build_reader
from dev_slm.eval.adapters import ModeBChoiceAdapter
from dev_slm.eval.scorecard import compute_isolated_entailment_metrics, run_five_pillar_eval
from dev_slm.eval.teach_adapt import TeachAdaptConfig, adapt_model_on_teach_choices, extract_teach_choice_episodes
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore
from dev_slm.model import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer


def _eval_entailment_with_premises(
    backend: TorchSlmEvalBackend,
    *,
    agent_name: str,
    seed: int = 42,
    quick: bool = True,
    num_shots: int = 4,
) -> dict[str, Any]:
    from entailment_lab import entailment  # type: ignore[import-not-found]

    en_suite = entailment.build_entailment_suite(seed=seed, trials_per_edge=1 if quick else 3)
    adapter = ModeBChoiceAdapter(
        backend,
        suite_name="entailment",
        suite=en_suite,
        num_shots=num_shots,
        include_premises=True,
        premise_mode="blind_multihop",
    )
    report = asdict(entailment.evaluate_entailment(adapter, en_suite, agent_name=agent_name))
    iso = compute_isolated_entailment_metrics(adapter.episode_outcomes)
    return {
        "overall_53": report["overall_trial_accuracy"],
        "isolated_48": iso["strictly_isolated_48_chains"]["trial_accuracy"],
        "report": report,
        "isolation_breakdown": iso,
    }


def run_full_checkpoint_eval(
    ckpt_path: Path,
    tokenizer_path: Path,
    *,
    store_dir: Path | None = None,
    keys_path: Path | None = None,
    out_path: Path | None = None,
    device: str = "cuda",
    quick: bool = True,
    max_items_per_rung: int | None = None,
    seed: int = 42,
    num_shots: int = 4,
    teach_steps: int = 60,
    teach_eval_loops: int = 8,
    eval_depths: Sequence[tuple[str, int, bool]] | None = None,
) -> dict[str, Any]:
    """Run zero_adapt (R8, R12, R8_nomem) + teach_lora across all entailment-lab pillars."""
    from entailment_lab import entailment, lrffc, reading, vpmts  # type: ignore[import-not-found]

    from dev_slm.eval.scorecard import _cap_suite_eval_items

    tok = DevelopmentalTokenizer.load(tokenizer_path)
    model, ckpt = load_checkpoint_model(ckpt_path, device=device)
    arch = str(ckpt.get("arch", "m3"))
    tier = str(ckpt.get("tier", "M3-10M-V8K"))
    label = f"{arch}-{tier}"

    store: TokenIdEpisodicStore | None = None
    if store_dir is not None and isinstance(model, RecursiveSLM) and model.cfg.use_episodic_memory:
        eff_keys = keys_path
        if eff_keys is None and (ckpt_path.parent / "episodic_keys.npz").exists():
            eff_keys = ckpt_path.parent / "episodic_keys.npz"
        store = TokenIdEpisodicStore.load(store_dir, keys_path=eff_keys)

    zero_adapt: dict[str, Any] = {}
    if eval_depths is None:
        eval_configs: list[tuple[str, int, TokenIdEpisodicStore | None]] = [
            ("R8", 8, store),
            ("R12", 12, store),
        ]
        if store is not None:
            eval_configs.append(("R8_nomem", 8, None))
    else:
        eval_configs = [(tag, loops, store if use_mem else None) for tag, loops, use_mem in eval_depths]

    for tag, loops, active_store in eval_configs:
        backend = build_reader(
            model,
            tok,
            device=device,
            eval_loops=loops if isinstance(model, RecursiveSLM) else None,
            episodic_store=active_store,
        )
        sc_np = run_five_pillar_eval(
            backend,
            agent_name=f"{label}-{tag}-noprem",
            seed=seed,
            quick=quick,
            max_items_per_rung=max_items_per_rung,
            include_premises=False,
            num_shots=num_shots,
        )
        ent_p = _eval_entailment_with_premises(
            backend,
            agent_name=f"{label}-{tag}-prem",
            seed=seed,
            quick=quick,
            num_shots=num_shots,
        )
        zero_adapt[tag] = {
            "scorecard_no_premises": sc_np,
            "entailment_with_premises": ent_p,
        }
        iso_acc = sc_np["pillars"]["3_benchmark_mastery"]["entailment"]["isolation_breakdown"][
            "strictly_isolated_48_chains"
        ]["trial_accuracy"]
        rd_acc = sc_np["pillars"]["3_benchmark_mastery"]["reading"]["overall_trial_accuracy"]
        print(
            f"[full_eval] {tag}: ent_np_iso48={iso_acc:.4f} ent_p_iso48={ent_p['isolated_48']:.4f} "
            f"reading={rd_acc:.4f}",
            flush=True,
        )

    # Disjoint teach_lora adaptation across the 4 choice suites.
    teach_cfg = TeachAdaptConfig(steps=teach_steps, eval_loops=teach_eval_loops, seed=seed)
    teach_lora: dict[str, Any] = {}

    def _run_teach_suite(suite_name: str, suite_obj: Any, eval_fn: Any) -> dict[str, Any]:
        adapted, stats = adapt_model_on_teach_choices(
            model,
            tok,
            extract_teach_choice_episodes(suite_name, suite_obj),
            teach_cfg,
            device=device,
            episodic_store=store,
        )
        t_backend = build_reader(
            adapted, tok, device=device, eval_loops=teach_eval_loops, episodic_store=store
        )
        adapter = ModeBChoiceAdapter(t_backend, suite_name=suite_name, suite=suite_obj, num_shots=num_shots)
        rep = asdict(eval_fn(adapter, suite_obj, agent_name=f"{label}-teach-{suite_name}"))
        return {"overall": rep["overall_trial_accuracy"], "adapt_stats": stats, "report": rep}

    vp_suite = _cap_suite_eval_items(
        vpmts.build_vpmts_suite(seed=seed, trials_per_item=1 if quick else 5), max_items_per_rung
    )
    teach_lora["vpmts"] = _run_teach_suite("vpmts", vp_suite, vpmts.evaluate_vpmts)

    rd_suite = _cap_suite_eval_items(
        reading.build_reading_suite(seed=seed, trials_per_letter=1 if quick else 5), max_items_per_rung
    )
    teach_lora["reading"] = _run_teach_suite("reading", rd_suite, reading.evaluate_reading)

    lr_suite = _cap_suite_eval_items(
        lrffc.build_lrffc_suite(seed=seed, trials_per_item=1 if quick else 5), max_items_per_rung
    )
    teach_lora["lrffc"] = _run_teach_suite("lrffc", lr_suite, lrffc.evaluate_lrffc)

    en_suite = _cap_suite_eval_items(
        entailment.build_entailment_suite(seed=seed, trials_per_edge=1 if quick else 3), max_items_per_rung
    )
    en_model, en_stats = adapt_model_on_teach_choices(
        model,
        tok,
        extract_teach_choice_episodes("entailment", en_suite),
        teach_cfg,
        device=device,
        episodic_store=store,
    )
    en_backend = build_reader(en_model, tok, device=device, eval_loops=teach_eval_loops, episodic_store=store)
    en_np_adapter = ModeBChoiceAdapter(
        en_backend, suite_name="entailment", suite=en_suite, num_shots=num_shots, include_premises=False
    )
    en_np_rep = asdict(entailment.evaluate_entailment(en_np_adapter, en_suite, agent_name=f"{label}-teach-ent-noprem"))
    en_np_iso = compute_isolated_entailment_metrics(en_np_adapter.episode_outcomes)
    en_p = _eval_entailment_with_premises(
        en_backend,
        agent_name=f"{label}-teach-ent-prem",
        seed=seed,
        quick=quick,
        num_shots=num_shots,
    )
    teach_lora["entailment"] = {
        "adapt_stats": en_stats,
        "no_premises": {
            "overall_53": en_np_rep["overall_trial_accuracy"],
            "isolated_48": en_np_iso["strictly_isolated_48_chains"]["trial_accuracy"],
            "report": en_np_rep,
            "isolation_breakdown": en_np_iso,
        },
        "with_premises": en_p,
    }

    payload: dict[str, Any] = {
        "arch": arch,
        "tier": tier,
        "ckpt": str(ckpt_path).replace("\\", "/"),
        "store": str(store_dir).replace("\\", "/") if store_dir is not None else None,
        "zero_adapt": zero_adapt,
        "teach_lora": teach_lora,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full 5-pillar entailment-lab eval (R8, R12, R8_nomem, teach_lora)."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, default=None)
    parser.add_argument("--keys-path", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--teach-steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    run_full_checkpoint_eval(
        args.ckpt,
        args.tokenizer,
        store_dir=args.store_dir,
        keys_path=args.keys_path,
        out_path=args.out_path,
        device=args.device,
        teach_steps=args.teach_steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
