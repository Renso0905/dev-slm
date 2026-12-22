"""Reproduce v6.9F attribution and paired shifts directly from the archived hit masks."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69f_rules import LOCK, decisions, design


def test_frozen_cohort_and_results():
    spec = design()
    d = read(Path("reports/bi_liquid_v69f.json"))
    assert spec["default"] == "Balanced 6M" and spec["training_targets"] == 0
    assert spec["ages"] == [2208, 2304] and len(spec["models"]) == 12
    assert d["plan_sha256"] == LOCK and d["panel"] == spec["panel"]
    assert decisions(d["records"], spec) == d["decisions"]


def test_contributions_from_paired_group_ids():
    d = read(Path("reports/bi_liquid_v69f.json"))

    def change(x, y):
        a, b = int(x["mask"], 16), int(y["mask"], 16)
        return (b & ~a).bit_count() - (a & ~b).bit_count()

    for seed, trace in d["records"].items():
        for age, row in trace.items():
            for method in ("lookup", "corrected", "fixed"):
                one, repeat, two, three = [
                    row["common"][k] if method == "fixed" else row[k][method] for k in ("one", "repeat", "two", "three")
                ]
                delta = d["decisions"]["deltas"][seed][age][method]
                assert change(one, repeat) == delta["repetition"]
                assert change(repeat, three) == delta["diversity"] == change(repeat, two) + change(two, three)
                assert change(one, three) == delta["total"] == delta["repetition"] + delta["diversity"]
