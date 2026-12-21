"""Test seed provenance, function preservation and the six-model decision thresholds."""

from pathlib import Path
from statistics import mean

import pytest
import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture

from dev_slm_liquid.balance_report import LIVE
from dev_slm_liquid.format_train import ORDERS
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6 import BACA6
from dev_slm_liquid.v6_train import POSITIONS
from dev_slm_liquid.v62_train import depths
from dev_slm_liquid.v63_expand import PLAN, expand, name
from dev_slm_liquid.v63_expand_eval import PRIMARY, SETTINGS, gates, scores, summary, totals, transfer_orders, verify
from dev_slm_liquid.v63_gain import path


def test_expansion_keeps_reader_and_traces_distinct_training_seed():
    small = BACA6.build(fixture(), "3M")
    seed = 6301
    rows = torch.arange(16, 38).view(1, 2, 11)
    model, schedule, info = expand(small, seed, rows)
    assert info["training_seed"] == seed and model.metadata()["seed"] == 1701
    assert info["source"] == small.metadata()["fingerprint"] and info["start"] == model.metadata()["fingerprint"]
    assert schedule == depths(seed, "depth") and schedule != depths(1701, "depth")
    assert [schedule.count(n) for n in (2, 4, 6)] == [512] * 3
    assert len({name(s) for _, s in PLAN}) == 6 and POSITIONS * len(PLAN) == 17_399_808
    ids = rows[0, :, :-1]
    for loops, gain in SETTINGS.values():
        actual = path(model, gain).forward_hidden(ids, num_loops=loops)[0]
        expected = small.neural.forward_hidden(ids, num_loops=loops)[0]
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


def test_verify_rejects_crossed_sources_stale_plans_and_failed_memory():
    meta = dict(seed=1701, variant="depth", entries=5_992_697, fingerprint="final")
    plan = dict(training_seed=6301, source="parent", start="init", stream="games")
    source = dict(seed=6301, parent=1701, stages=dict(balanced=dict(fingerprint="parent")))
    fit = dict(**meta, **plan, before=LIVE, after=LIVE, positions=POSITIONS, loss_by_64=[2.0] * 24)
    verify(meta, fit, plan, source)
    for key in ("stream", "fingerprint", "training_seed", "seed", "before", "after", "positions", "loss_by_64"):
        with pytest.raises(ValueError):
            verify(meta, {**fit, key: []}, plan, source)
    for key, value in (("seed", 6302), ("parent", 1702), ("stages", dict(balanced=dict(fingerprint="other")))):
        with pytest.raises(ValueError):
            verify(meta, fit, plan, {**source, key: value})


def test_six_seed_totals_preserve_historical_rates_and_strict_attention():
    data = dict(solved=list(range(7)), wheels=140)
    data["followup"] = dict(solved=[list(range(7))] * 6 + [list(range(6))] * 2, fresh=dict(correct=7291, nll=2.8))
    row = dict(**scores(data), match=0.40)
    rows = [row] * 5 + [dict(row, match=0.4001)]
    result = totals(rows)
    assert result == dict(groups=42, reorders=324, wheels=840, hits=43746, nll=2.8, above_40=1)
    assert all(gates(result).values())
    for key, value in dict(groups=41, reorders=323, wheels=839, hits=43745, nll=2.80001).items():
        assert sum(gates({**result, key: value}).values()) == 4
    with pytest.raises(ValueError):
        totals(rows[:-1])
    assert SETTINGS[PRIMARY] == (2, 5)
    with pytest.raises(ValueError):
        summary([dict(reader=1701, seed=6301)] * 6)


def test_transfer_replication_preserves_outcomes_and_excludes_training_orders():
    assert not {"BAX", "BXA"}.intersection(ORDERS)
    panels = transfer_orders(Words(), [])
    assert len(panels) == 8
    for panel in panels:
        assert set(panel) == {"original", "BXA", "BAX", "new_words"}
        for i, original in enumerate(panel["original"]):
            x, a, b = original.prompt.splitlines()[-1].split()
            assert panel["BXA"][i].prompt.splitlines()[-1].split() == [b, x, a]
            assert panel["BAX"][i].prompt.splitlines()[-1].split() == [b, a, x]
    with pytest.raises(ValueError, match="Repeated prompt"):
        transfer_orders(Words(), [panels[0]["original"]])


def test_published_expansion_scorecard_is_paired_and_recomputable():
    report = read(Path("reports/bi_liquid_v63_expansion.json"))
    records = report["records"]
    for r in records:
        assert r["plan"]["training_seed"] == r["seed"]
        assert r["before"] == r["after"] == LIVE
        assert r["plan"]["positions"] == POSITIONS
        assert r["fingerprint"] != r["plan"]["start"]
        for row in r["settings"].values():
            for key, changes in row["retention"].items():
                assert changes["kept"] + changes["lost"] == r["baseline"][key]
                assert changes["kept"] + changes["added"] == row[key]
    for field in ("source", "stream", "depth_digest", "start"):
        assert len({r["plan"][field] for r in records}) == 6
    assert summary(records) == {k: v for k, v in report.items() if k not in ("device", "torch")}


def test_extra_pass_check_uses_new_panels_and_all_six_models():
    check = read(Path("reports/bi_liquid_v63_expansion_check.json"))
    previous = read(Path("reports/bi_liquid_v63_gain.json"))["reserve"]
    assert all(check[k] != previous[k] for k in ("story", "orders"))
    assert set(check["seeds"]) == {str(s) for _, s in PLAN}
    for d in ("2", "4"):
        rows = [seed[d] for seed in check["seeds"].values()]
        assert all(0 <= r["hits"] <= 16384 and 0 <= r["reorders"] <= 96 for r in rows)
        assert check["totals"][d] == dict(
            hits=sum(r["hits"] for r in rows),
            reorders=sum(r["reorders"] for r in rows),
            nll=mean(r["nll"] for r in rows),
        )
