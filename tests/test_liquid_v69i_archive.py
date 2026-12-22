"""Rebuild every v6.9I decision from the complete rehearsal record and the saved masks."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69h_rules import decisions
from dev_slm_liquid.v69i_eval import cohort
from dev_slm_liquid.v69i_train import LOCK, design


def test_replication_from_locked_inputs_and_training():
    spec = design()
    replay = read(Path("reports/bi_liquid_v69i_replay.json"))
    data = read(Path("reports/bi_liquid_v69i.json"))
    full = cohort(spec, replay)
    assert data["plan_sha256"] == replay["plan_sha256"] == LOCK and data["panel"] == spec["panel"]
    assert data["models"] == full["models"]
    assert len(data["records"]) == 12 and sum(len(x) for x in data["records"].values()) == 24
    assert decisions(data["records"], full) == data["decisions"]


def test_independent_reliability_from_group_identities():
    d = read(Path("reports/bi_liquid_v69i.json"))
    passes = []
    for seed, trace in d["records"].items():
        failures = []
        for layouts in trace.values():
            for prefix in ("", "fixed_"):
                for cells in layouts.values():
                    worst = {}
                    balanced = {}
                    for arm in ("rows", "starts"):
                        counts = {code: int(cell[prefix + arm]["mask"], 16).bit_count() for code, cell in cells.items()}
                        balanced[arm] = counts.pop("222")
                        worst[arm] = min(counts.values())
                    failures.append(worst["starts"] < worst["rows"] + 5 or balanced["starts"] + 2 < balanced["rows"])
        assert len(failures) == 20
        # The per-order lower bound implies the same overall bound.
        if not any(failures):
            passes.append(seed)
    assert sorted(passes) == d["decisions"]["passes"]["joint"]["reliable"]
    assert (len(passes) >= 9) == d["decisions"]["passed"]["reliable"]
