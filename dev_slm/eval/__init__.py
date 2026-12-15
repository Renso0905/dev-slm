"""Read-only entailment-lab Mode B/A evaluation adapters and 5-pillar scorecard."""

from __future__ import annotations

from dev_slm.eval.adapters import (
    BalancedClusteringSortAdapter,
    DeterministicDryRunBackend,
    GenerativeSortAdapter,
    ModeBChoiceAdapter,
    ModeBIntraverbalAdapter,
    SlmEvalBackend,
    balanced_kmeans_partition,
)
from dev_slm.eval.capabilities import (
    CapabilitiesConfig,
    compute_fluency_metrics,
    format_capabilities_transcript,
    run_capabilities_probe,
)
from dev_slm.eval.prompts import (
    build_few_shot_prompt,
    build_mode_a_diagnostic_cloze,
    format_choice_continuations,
    retrieve_entailment_premises,
    select_entailment_shots,
    select_intraverbal_shots,
    select_lrffc_shots,
    select_reading_shots,
    select_sorting_shots,
    select_vpmts_shots,
)
from dev_slm.eval.scorecard import compute_isolated_entailment_metrics, run_five_pillar_eval
from dev_slm.eval.teach_adapt import (
    TeachAdaptConfig,
    adapt_model_on_teach_choices,
    adapt_model_on_teach_pairs,
    extract_teach_choice_episodes,
    extract_teach_pairs,
)
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, extract_episodic_query_text, load_checkpoint_model

__all__ = [
    "BalancedClusteringSortAdapter",
    "CapabilitiesConfig",
    "DeterministicDryRunBackend",
    "GenerativeSortAdapter",
    "ModeBChoiceAdapter",
    "ModeBIntraverbalAdapter",
    "SlmEvalBackend",
    "TeachAdaptConfig",
    "TorchSlmEvalBackend",
    "adapt_model_on_teach_choices",
    "adapt_model_on_teach_pairs",
    "balanced_kmeans_partition",
    "build_few_shot_prompt",
    "build_mode_a_diagnostic_cloze",
    "compute_fluency_metrics",
    "compute_isolated_entailment_metrics",
    "extract_episodic_query_text",
    "extract_teach_choice_episodes",
    "extract_teach_pairs",
    "format_capabilities_transcript",
    "format_choice_continuations",
    "load_checkpoint_model",
    "retrieve_entailment_premises",
    "run_capabilities_probe",
    "run_five_pillar_eval",
    "select_entailment_shots",
    "select_intraverbal_shots",
    "select_lrffc_shots",
    "select_reading_shots",
    "select_sorting_shots",
    "select_vpmts_shots",
]
