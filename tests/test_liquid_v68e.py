"""Bi-Liquid BACA v6.8E stream matching, replication decision and scorecard checks."""

from pathlib import Path

import pytest
import torch

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_rescue import EVERY
from dev_slm_liquid.v68_receiver import START
from dev_slm_liquid.v68b_train import BATCH, LAST, NEW, STEPS, WIDTH
from dev_slm_liquid.v68d_train import TARGETS
from dev_slm_liquid.v68e_eval import AGES, compare, strong, total
from dev_slm_liquid.v68e_swaps import comparisons
from dev_slm_liquid.v68e_train import ARMS, FRESH, LATE, REFERENCE, SEED, fork, mix, verify

REPORT = Path("reports/bi_liquid_v68e.json")


def synthetic():
    return {s: torch.arange(LAST) + s * LAST for s in (SEED, NEW, *FRESH)}


def test_absolute_indices_and_control_block():
    streams = synthetic()
    for stream in FRESH:
        runs = {k: mix(streams, stream, k) for k in ARMS}
        assert len({digest(v) for v in runs.values()}) == 4
        for arm, data in runs.items():
            n = fork(arm)
            assert torch.equal(data[:n], streams[SEED][:n])
            assert torch.equal(data[1152:], streams[stream][1152:])
            if arm == "block":
                assert torch.equal(data[960:1152], streams[NEW][960:1152])
            else:
                assert torch.equal(data[n:], streams[stream][n:])
        for a, b, i, j in (("672", "960", 672, 960), ("960", "1152", 960, 1152), ("960", "block", 960, 1152)):
            assert torch.equal(torch.where(runs[a] != runs[b])[0], torch.arange(i, j))
    assert all(torch.equal(v, synthetic()[s]) for s, v in streams.items())
    with pytest.raises(ValueError):
        mix(streams, NEW, "960")
    with pytest.raises(ValueError):
        mix(streams, FRESH[0], "1344")


def test_block_identity_includes_post_switch_loss():
    streams = synthetic()
    data = mix(streams, FRESH[0], "block")
    info = dict(
        seed=SEED,
        tag="960",
        fork=960,
        targets=TARGETS,
        prefix=digest(data[:960]),
        suffix=digest(data[960:]),
        hashes={str(i): i for i in (*range(960, START, EVERY), *STEPS)},
        losses={str(i): 0 for i in range(1056, LAST + 1, EVERY)},
    )
    old = {"960": info}
    record = verify(info, streams, FRESH[0], "block", old)
    assert record["tail"] == digest(streams[FRESH[0]][1152:])
    for field in ("hashes", "losses"):
        for step in ("1056", "1152"):
            changed = {**info, field: {**info[field], step: -1}}
            with pytest.raises(ValueError, match="block drift"):
                verify(changed, streams, FRESH[0], "block", old)
    with pytest.raises(ValueError, match="training stream"):
        verify(info, streams, FRESH[0], "960", old)


def trace(groups, aligned=0.80, response=1):
    return {str(i): dict(corrected=dict(groups=groups), aligned=aligned, D=response) for i in AGES}


def test_primary_comparison_is_paired_and_strict():
    traces = {"672": trace(1), "960": trace(2), "1152": trace(2), "block": trace(5)}
    traces["960"]["1632"]["corrected"]["groups"] = 300
    assert not compare(traces)["win"]
    traces["960"]["1728"]["corrected"]["groups"] = 9
    result = compare(traces)
    assert result["win"] and not result["strong"]["960"]
    assert result["differences"] == {"960-672": 2, "960-1152": 1, "block-960": 2}
    assert strong(trace(35))
    assert not strong(trace(34))
    assert not strong(trace(35, 0.7999))
    assert not strong(trace(35, response=0))
    with pytest.raises(ValueError):
        compare({**traces, "discovery": trace(69)})


def test_archived_matched_budgets_and_hashes():
    card = read(REPORT)
    ref = read(REFERENCE)
    assert tuple(map(int, card["records"])) == FRESH == (680501, 680502, 680503, 680504)
    assert len(set(card["plan"]["streams"].values())) == 4
    assert all(card[k] == ref[k] for k in ("prompts", "labels", "reassigned"))
    old = ref["records"][str(SEED)]
    assert len({rows["960"]["tail"] for rows in card["records"].values()}) == 4
    assert len({r["full"] for rows in card["records"].values() for r in rows.values()}) == 16
    assert len({rows["block"]["block"] for rows in card["records"].values()}) == 1
    for stream, rows in card["records"].items():
        assert tuple(rows) == ARMS
        assert len({r["tail"] for r in rows.values()}) == 1
        assert rows["672"]["early"] != rows["960"]["early"] == rows["1152"]["early"] == rows["block"]["early"]
        assert rows["672"]["block"] == rows["960"]["block"]
        assert len({r["block"] for r in rows.values()}) == 3
        for arm, r in rows.items():
            n = fork(arm)
            assert (r["stream"], r["arm"], r["seed"], r["fork"]) == (int(stream), arm, 6301, n)
            assert r["targets"] == LAST * BATCH * (WIDTH - 1) == 4349952
            assert r["prefix"] == old[str(n)]["prefix"]
            assert r["hashes"][str(n)] == old[str(n)]["hashes"][str(n)]
            assert tuple(map(int, r["losses"])) == tuple(range(n + EVERY, LAST + 1, EVERY))
            assert tuple(map(int, r["hashes"])) == (*range(n, START, EVERY), *STEPS)
        for k in ("hashes", "losses"):
            for i in ("1056", "1152"):
                assert rows["block"][k][i] == old["960"][k][i]


def test_archived_scores_and_differences():
    card = read(REPORT)
    assert tuple(card["plan"]["late"]) == LATE == tuple(range(1728, 2305, 96))
    assert total(read(REFERENCE)["records"]["6301"]["960"]["trace"]) == 7 * 69
    for stream, rows in card["records"].items():
        traces = {k: r["trace"] for k, r in rows.items()}
        assert compare(traces) == card["paired"][stream]
        for scores in traces.values():
            assert tuple(map(int, scores)) == AGES
            for r in [*scores.values(), scores["2304"]["reassigned"]]:
                assert 0 <= r["aligned"] <= 1
                for key in ("corrected", "native", "reversed"):
                    v = r[key]
                    assert 0 <= 8 * v["groups"] <= 2 * v["pairs"] <= v["words"] <= 2400
            assert scores["1632"]["first"] == scores["1632"]["D"] == scores["1632"]["recurrence"]


def test_transitions_select_first_late_crossing_and_matched_960():
    rows = {arm: dict(trace=trace(0)) for arm in ARMS}
    rows["1152"]["trace"] = trace(55)
    rows["1152"]["trace"]["1728"]["corrected"]["groups"] = 34
    rows["block"]["trace"] = trace(55, 0.75)
    assert comparisons(rows) == [("1152", 1824), ("960", 1824)]
    rows["960"]["trace"] = trace(45)
    assert comparisons(rows) == [("1152", 1824), ("960", 1728), ("960", 1824)]


def test_archived_reciprocal_swaps():
    card = read(REPORT)
    swaps = read(Path("reports/bi_liquid_v68e_swaps.json"))
    assert all(swaps[k] == card[k] for k in ("prompts", "labels"))
    assert set(swaps["records"]) == {
        f"{stream}.{arm}.{right}" for stream, rows in card["records"].items() for arm, right in comparisons(rows)
    }
    for key, row in swaps["records"].items():
        left, right = row["steps"]
        assert key == f"{row['stream']}.{row['arm']}.{right}"
        assert left == right - EVERY
        assert len(row["cells"]) == 8
        trace_rows = card["records"][str(row["stream"])][row["arm"]]["trace"]
        for side, i in enumerate((left, right)):
            own = row["cells"][f"{side}." + str(side) * 4]
            assert own["D"] == pytest.approx(trace_rows[str(i)]["D"], abs=1e-6)
            assert all(own[k] == v for k, v in trace_rows[str(i)]["corrected"].items())
