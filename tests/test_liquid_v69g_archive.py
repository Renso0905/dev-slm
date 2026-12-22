"""Reproduce frequency comparisons from the v6.9G group identities."""

from pathlib import Path

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v69g_rules import LOCK, decisions, design


def test_frequency_archive_is_complete():
    s = design()
    d = read(Path("reports/bi_liquid_v69g.json"))
    assert d["plan_sha256"] == LOCK and s["panel"] == d["panel"]
    assert len(s["models"]) == 12 and s["ages"] == [2208, 2304]
    assert s["training_targets"] == 0 and s["default"] == "Balanced 6M"
    assert len(set(d["panel"]["prompts"].values())) == 13
    assert decisions(d["records"], s) == d["decisions"]


def test_paired_gain_minus_loss_from_group_masks():
    s = design()
    d = read(Path("reports/bi_liquid_v69g.json"))
    for seed, trace in d["records"].items():
        for age, panels in trace.items():
            for view, prefix in (("automatic", ""), ("final", "fixed_")):
                for family, names in s["families"].items():
                    for arm in ("starts", "sample"):
                        net = 0
                        for name in names:
                            a = int(panels[name][prefix + arm]["mask"], 16)
                            b = int(panels[name][prefix + "rows"]["mask"], 16)
                            net += (a & ~b).bit_count() - (b & ~a).bit_count()
                        assert net == d["decisions"]["sums"][seed][age][view][family][arm]
