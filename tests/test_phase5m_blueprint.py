"""Check only the public design. No benchmark access, trial creation or model imports."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/PHASE5M_BLUEPRINT.md"


def read(path):
    return json.loads((ROOT / path).read_bytes())


PLAN = read("configs/phase5m_blueprint.json")
K = read("configs/phase5k.json")


def test_design_scope_and_predecessors():
    assert PLAN["status"] == "proposal" and PLAN["phase6"] == "hold"
    for k in ("implementation", "training_authorized", "confirmation_authorized"):
        assert PLAN[k] is False
    d = PLAN["design"]
    assert d["fresh_facts"] == "after_checkpoint_commitment"
    assert d["independent_generators"] and d["private_support_sets"]
    assert not d["export_to_training"] and not d["feedback_to_controller"] and not d["legacy_score_pooling"]
    assert d["primary_policy"] == "fixed_library" and d["model_directed"] == "future_separate_track"
    assert PLAN["analysis"]["primary_numeric_pass_gate"] is None
    assert PLAN["analysis"]["scope_breach"] == "invalidate"
    ref = PLAN["references"]
    assert ref["experience_version"] == read("reports/unified_2m_phase5l.json")["version"]
    assert ref["capabilities"] == K["schema"] and ref["development_metric"] == K["evaluation"]["metric"]
    assert set(ref["legacy_read_only_blobs"]) == {
        "docs/REQUIREMENTS.md",
        "docs/ARCHITECTURE.md",
        "entailment_lab/mastery.py",
    }


def test_mapping_preserves_all_capabilities():
    core = PLAN["core"]
    assert set(PLAN["skills"]) == {s["id"] for s in K["skills"]}
    assert set(PLAN["facets"]) == {s["id"] for s in K["facets"]}
    required = {c["id"]: c["behavior"] for c in K["external_information"]["conditions"]}
    assert core["expected"] == required
    assert {c for values in PLAN["facets"].values() for c in values} == set(required)
    assert set(core["paired_conditions"]) == {"search", "paraphrase", "goal", "fact", "rule", "irrelevant"}
    assert core["paired_access"] == ["fixed_library", "supplied"]
    assert len(core["other_turns"]) == len(set(core["other_turns"])) == 8
    assert not set(core["paired_conditions"]) & set(core["other_turns"])
    assert set(core["paired_conditions"] + core["other_turns"] + ["supplied", "explain"]) == set(required) | {
        "direct_lookup"
    }
    categories = PLAN["diagnostics"]
    targets = set(core["strata"]["operation"] + categories["relational"] + categories["foundation"])
    assert set(PLAN["skills"].values()) <= targets | set(required) | {"acquisition"}


def test_reader_and_sampling_budget():
    p = PLAN["profile"]
    pilot = read("configs/unified_2m_pilot.json")
    assert p["tier"] == pilot["tier"] and p["weights"] == "frozen" and not p["options_visible"]
    assert p["max_prompt_ids"] + p["register_ids"] + p["emitted_ids_per_turn"] == p["context_ids"] == pilot["context"]
    assert p["emitted_ids_per_turn"] == K["evaluation"]["emission_ids"]
    assert p["search_calls"] == K["evaluation"]["searches"]
    for k in ("loops", "source_ids"):
        assert p[k] == K["evaluation"][k]
    d = PLAN["diagnostics"]
    assert d["acquisition"]["doses"] == K["acquisition"]["doses"]
    assert d["acquisition"]["identifiable_from"] == 2
    core = PLAN["core"]
    factors = math.prod(len(set(v)) for v in core["strata"].values())
    assert factors * core["families_per_stratum"] == core["families_per_domain"]
    worlds = p["domains"] * core["families_per_domain"]
    panel = p["domains"] * d["families_per_panel_per_domain"]
    families = panel * len(set(d["foundation"]))
    relations = panel * len(set(d["relational"]))
    turns = worlds * (len(core["paired_access"]) * len(core["paired_conditions"]) + len(core["other_turns"]))
    v = d["variants_per_panel_family"]
    acquisition = panel * len(d["acquisition"]["doses"]) * d["acquisition"]["orders"]
    extension = PLAN["extensions"]["explanation"]
    assert PLAN["planned_counts"] == dict(
        core_families=worlds,
        core_turns=turns,
        foundation_turns=families * v,
        relational_turns=relations * v,
        acquisition_turns=acquisition,
        automated_families=worlds + families + relations + panel,
        automated_turns=turns + (families + relations) * v + acquisition,
        optional_explanation_turns=extension["turns"] * extension["sample_per_domain"] * p["domains"],
    )
    text = DOC.read_text(encoding="utf8")
    assert all(f"{n:,}" in text for n in PLAN["planned_counts"].values())


def test_handoff_links():
    for name in re.findall(r"\]\(([^)]+)\)", DOC.read_text(encoding="utf8")):
        assert (DOC.parent / name.split("#")[0]).is_file()
    walk = (DOC.parent / "PHASE5M_OVERVIEW.html").read_text(encoding="utf8")
    assert walk.count("<button ") == 9 and walk.count('aria-pressed="true"') == 1
    assert "https://" not in walk and "fetch(" not in walk
