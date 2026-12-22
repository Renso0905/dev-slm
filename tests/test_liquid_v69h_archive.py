"""Verify the locked worst-case decisions from v6.9H group identities."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69h_rules import LOCK, decisions, design


def test_v69h_archive():
    spec = design()
    d = read(Path("reports/bi_liquid_v69h.json"))
    assert d["plan_sha256"] == LOCK and d["panel"] == spec["panel"]
    assert spec["training_targets"] == 0 and spec["default"] == "Balanced 6M"
    assert len(spec["models"]) == 12 and spec["ages"] == [2208, 2304]
    assert len({fp for cells in d["panel"]["prompts"].values() for fp in cells.values()}) == 20
    assert decisions(d["records"], spec) == d["decisions"]


def test_v69h_independent_minima_and_paired_thresholds():
    d = read(Path("reports/bi_liquid_v69h.json"))
    success = []
    for k, trace in d["records"].items():
        passed = True
        for age, panels in trace.items():
            for view, prefix in (("automatic", ""), ("final", "fixed_")):
                minimum = {}
                for m in ("rows", "starts"):
                    minimum[m] = {
                        o: min(int(x[c][prefix + m]["mask"], 16).bit_count() for c in ("411", "141", "114"))
                        for o, x in panels.items()
                    }
                delta = min(minimum["starts"].values()) - min(minimum["rows"].values())
                assert delta == d["decisions"]["comparisons"][k][age][view]["gain"]
                passed &= delta >= 5 and all(
                    minimum["starts"][o] >= minimum["rows"][o] + 5
                    and x["222"][prefix + "starts"]["groups"] >= x["222"][prefix + "rows"]["groups"] - 2
                    for o, x in panels.items()
                )
        if passed:
            success.append(k)
    assert sorted(success) == d["decisions"]["passes"]["joint"]["reliable"]
    assert (len(success) >= 9) == d["decisions"]["passed"]["reliable"]
