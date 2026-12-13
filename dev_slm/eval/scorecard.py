"""Read-only entailment-lab runner and 5-pillar JSON scorecard writer (incl. 48-chain slice)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

from dev_slm.data.leakage_filter import CROSS_SUITE_COOCCURRING_CHAIN_IDS
from dev_slm.eval.adapters import (
    BalancedClusteringSortAdapter,
    GenerativeSortAdapter,
    ModeBChoiceAdapter,
    ModeBIntraverbalAdapter,
    SlmEvalBackend,
)


def compute_isolated_entailment_metrics(
    outcomes: Sequence[dict[str, Any]],
    *,
    excluded_chain_ids: frozenset[str] = CROSS_SUITE_COOCCURRING_CHAIN_IDS,
) -> dict[str, Any]:
    """Compute strictly isolated 48-chain Entailment metrics alongside official 53-chain totals."""
    all_total = len(outcomes)
    all_correct = sum(int(o["correct"]) for o in outcomes)

    iso = [o for o in outcomes if o.get("chain_id") not in excluded_chain_ids]
    iso_total = len(iso)
    iso_correct = sum(int(o["correct"]) for o in iso)

    per_rung: dict[str, dict[str, float | int]] = {}
    for o in iso:
        rung = str(o["rung"])
        entry = per_rung.setdefault(rung, {"correct": 0, "trials": 0, "accuracy": 0.0})
        entry["correct"] = int(entry["correct"]) + int(o["correct"])
        entry["trials"] = int(entry["trials"]) + 1
    for entry in per_rung.values():
        trials = int(entry["trials"])
        entry["accuracy"] = (int(entry["correct"]) / trials) if trials else 0.0

    return {
        "official_53_chains": {
            "correct": all_correct,
            "trials": all_total,
            "trial_accuracy": (all_correct / all_total) if all_total else 0.0,
        },
        "strictly_isolated_48_chains": {
            "excluded_chain_ids": sorted(excluded_chain_ids),
            "correct": iso_correct,
            "trials": iso_total,
            "trial_accuracy": (iso_correct / iso_total) if iso_total else 0.0,
            "per_rung": per_rung,
        },
    }


def _cap_suite_eval_items(suite: Any, max_items_per_rung: int | None) -> Any:
    if max_items_per_rung is None:
        return suite
    from dataclasses import replace

    from entailment_lab import vpmts  # type: ignore[import-not-found]

    capped: dict[Any, tuple[Any, ...]] = {}
    for rung, episodes in suite.eval_rungs.items():
        if isinstance(suite, vpmts.VpmtsSortSuite):
            capped[rung] = episodes[:max_items_per_rung]
        else:
            item_ids = list(dict.fromkeys(ep.item_id for ep in episodes))
            keep = set(item_ids[:max_items_per_rung])
            capped[rung] = tuple(ep for ep in episodes if ep.item_id in keep)
    return replace(suite, eval_rungs=capped)


def run_five_pillar_eval(
    backend: SlmEvalBackend,
    *,
    agent_name: str,
    seed: int = 42,
    quick: bool = True,
    max_items_per_rung: int | None = None,
    include_premises: bool = False,
    premise_mode: str = "blind_multihop",
    num_shots: int = 4,
    telemetry: dict[str, Any] | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 6 unmodified entailment-lab suites and build a 5-pillar JSON scorecard."""
    from entailment_lab import entailment, intraverbal, lrffc, reading, vpmts  # type: ignore[import-not-found]

    started = perf_counter()
    suite_reports: dict[str, Any] = {}

    # 1. VP-MTS matching
    vp_suite = _cap_suite_eval_items(
        vpmts.build_vpmts_suite(seed=seed, trials_per_item=1 if quick else 5), max_items_per_rung
    )
    vp_adapter = ModeBChoiceAdapter(backend, suite_name="vpmts", suite=vp_suite, num_shots=num_shots)
    suite_reports["vpmts"] = asdict(vpmts.evaluate_vpmts(vp_adapter, vp_suite, agent_name=agent_name))

    # 2. VP-MTS unmodeled sorting (report static_e, contextual_in_prompt, and generative separately)
    sort_suite = _cap_suite_eval_items(
        vpmts.build_vpmts_sorting_suite(seed=seed, num_trials=1 if quick else 5), max_items_per_rung
    )
    sort_static = BalancedClusteringSortAdapter(backend, mode="static_e", seed=seed)
    sort_ctx = BalancedClusteringSortAdapter(backend, mode="contextual_in_prompt", seed=seed)
    sort_gen = GenerativeSortAdapter(backend, suite=sort_suite, num_shots=min(3, num_shots))
    suite_reports["vpmts_sorting"] = {
        "static_e": asdict(vpmts.evaluate_vpmts_sorting(sort_static, sort_suite, agent_name=f"{agent_name}:static_e")),
        "contextual_in_prompt": asdict(
            vpmts.evaluate_vpmts_sorting(sort_ctx, sort_suite, agent_name=f"{agent_name}:contextual")
        ),
        "generative": {
            **asdict(vpmts.evaluate_vpmts_sorting(sort_gen, sort_suite, agent_name=f"{agent_name}:generative")),
            "sort_repairs": sort_gen.sort_repairs,
            "raw_exact_trials": sort_gen.raw_exact_trials,
        },
    }

    # 3. LRFFC
    lr_suite = _cap_suite_eval_items(
        lrffc.build_lrffc_suite(seed=seed, trials_per_item=1 if quick else 5), max_items_per_rung
    )
    lr_adapter = ModeBChoiceAdapter(backend, suite_name="lrffc", suite=lr_suite, num_shots=num_shots)
    suite_reports["lrffc"] = asdict(lrffc.evaluate_lrffc(lr_adapter, lr_suite, agent_name=agent_name))

    # 4. Intraverbal
    iv_suite = _cap_suite_eval_items(intraverbal.build_intraverbal_suite(seed=seed), max_items_per_rung)
    iv_adapter = ModeBIntraverbalAdapter(backend, suite=iv_suite, num_shots=num_shots)
    suite_reports["intraverbal"] = asdict(intraverbal.evaluate_intraverbal(iv_adapter, iv_suite, agent_name=agent_name))

    # 5. Reading
    rd_suite = _cap_suite_eval_items(
        reading.build_reading_suite(seed=seed, trials_per_letter=1 if quick else 5), max_items_per_rung
    )
    rd_adapter = ModeBChoiceAdapter(backend, suite_name="reading", suite=rd_suite, num_shots=num_shots)
    suite_reports["reading"] = asdict(reading.evaluate_reading(rd_adapter, rd_suite, agent_name=agent_name))

    # 6. Entailment (53-chain official + 48-chain strictly isolated breakdown)
    en_suite = _cap_suite_eval_items(
        entailment.build_entailment_suite(seed=seed, trials_per_edge=1 if quick else 3), max_items_per_rung
    )
    en_adapter = ModeBChoiceAdapter(
        backend,
        suite_name="entailment",
        suite=en_suite,
        num_shots=num_shots,
        include_premises=include_premises,
        premise_mode=premise_mode,
    )
    en_report = asdict(entailment.evaluate_entailment(en_adapter, en_suite, agent_name=agent_name))
    en_report["isolation_breakdown"] = compute_isolated_entailment_metrics(en_adapter.episode_outcomes)
    suite_reports["entailment"] = en_report

    elapsed = perf_counter() - started
    extra_tel = telemetry or {}
    scorecard: dict[str, Any] = {
        "schema_version": "dev-slm-scorecard-v1.2",
        "agent_name": agent_name,
        "eval_protocol": {
            "mode": "mode_b_official",
            "seed": seed,
            "quick": quick,
            "max_items_per_rung": max_items_per_rung,
            "include_premises": include_premises,
            "premise_mode": premise_mode if include_premises else "none_frozen_store_only",
            "num_shots": num_shots,
        },
        "pillars": {
            "1_compute_and_wallclock": extra_tel.get(
                "compute_and_wallclock", {"eval_elapsed_seconds": round(elapsed, 3)}
            ),
            "2_vram_footprint_gb": extra_tel.get("vram_footprint_gb", {}),
            "3_benchmark_mastery": suite_reports,
            "4_training_gpu_hours": extra_tel.get("training_gpu_hours", {}),
            "5_depth_extrapolation": extra_tel.get("depth_extrapolation", {}),
        },
    }
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(scorecard, indent=2, default=str), encoding="utf-8")
    return scorecard
