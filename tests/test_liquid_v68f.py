"""Matched prefixes, held-out continuations and the v6.8F scorecard."""

from pathlib import Path

import pytest
import torch

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_rescue import EVERY
from dev_slm_liquid.v68b_train import LAST, NEW
from dev_slm_liquid.v68d_train import TARGETS
from dev_slm_liquid.v68e_eval import AGES
from dev_slm_liquid.v68e_train import LATE, REFERENCE, SEED
from dev_slm_liquid.v68f_eval import SELECTED, compare, summary, validate
from dev_slm_liquid.v68f_swaps import crossing
from dev_slm_liquid.v68f_train import COLUMNS, HISTORIES, JOIN, PREVIOUS, RUNS, SOURCE, trajectory

REPORT = Path("reports/bi_liquid_v68f.json")


def synthetic():
    return {k: torch.arange(LAST) + LAST * k for k in (SEED, *COLUMNS)}


def test_three_histories_and_five_exact_tails():
    streams = synthetic()
    assert RUNS == (680201, 680501, 680502, 680504)
    assert SOURCE == 680503
    rows = {h: [trajectory(streams, h, s) for s in COLUMNS] for h in HISTORIES}
    for h, seq in rows.items():
        assert len({digest(v[:JOIN]) for v in seq}) == 1
        for tail, v in zip(COLUMNS, seq, strict=True):
            assert torch.equal(v[: int(h)], streams[SEED][: int(h)])
            if h == "960":
                assert torch.equal(v[960:JOIN], streams[NEW][960:JOIN])
            if h == "672":
                assert torch.equal(v[672:JOIN], streams[SOURCE][672:JOIN])
            assert torch.equal(v[JOIN:], streams[tail][JOIN:])
    assert len({digest(v) for seq in rows.values() for v in seq}) == 15
    assert all(torch.equal(x, synthetic()[k]) for k, x in streams.items())
    with pytest.raises(ValueError):
        trajectory(streams, "672", SEED)
    with pytest.raises(ValueError):
        trajectory(streams, "384", NEW)


def test_mismatched_forks_and_tails_rejected():
    streams = synthetic()
    data = trajectory(streams, "672", NEW)
    record = dict(
        seed=SEED,
        tail=NEW,
        fork=JOIN,
        targets=TARGETS,
        prefix=digest(data[:JOIN]),
        suffix=digest(data[JOIN:]),
        full=digest(data),
        hashes={str(i): i for i in range(JOIN, LAST + 1, EVERY)},
        losses={str(i): 0 for i in range(JOIN + EVERY, LAST + 1, EVERY)},
    )
    validate(record, data, NEW, JOIN)
    for k, v in dict(
        fork=672, tail=SOURCE, targets=TARGETS - 1, losses={}, suffix=digest(streams[SOURCE][JOIN:])
    ).items():
        with pytest.raises(ValueError):
            validate({**record, k: v}, data, NEW, JOIN)
    with pytest.raises(ValueError):
        validate(record, data, NEW, JOIN + 1)


def test_exclusion_uses_the_discovery_for_each_history():
    matrix = {
        h: {s: dict(late=[100 if s == SELECTED[h] else 1] * len(LATE), strong=s == SELECTED[h]) for s in COLUMNS}
        for h in HISTORIES
    }
    result = compare(matrix)
    for h, stats in result["leave_discovery_out"].items():
        assert stats == dict(excluded=SELECTED[h], strong=0, mean=1)
    assert result["differences"][SOURCE] == {"1152": 99, "960": 99}
    assert result["differences"][NEW] == {"1152": 0, "960": -99}
    matrix["672"].pop(NEW)
    with pytest.raises(ValueError, match="Incomplete matrix"):
        compare(matrix)


def test_archive_matches_all_fifteen_trajectories():
    d, e, card = map(read, (REFERENCE, PREVIOUS, REPORT))
    assert all(d[k] == e[k] == card[k] for k in ("prompts", "reassigned", "labels"))
    assert len(set(card["prefixes"].values())) == 3 and len(set(card["tails"].values())) == 5
    assert tuple(map(int, card["records"])) == RUNS
    assert len({r["moments"] for r in card["records"].values()}) == 1
    base = e["records"][str(SOURCE)]["672"]
    for key, r in card["records"].items():
        assert r["tail"] == int(key) and r["fork"] == 1152 and r["seed"] == 6301
        assert r["targets"] == 4349952
        assert r["prefix"] == card["prefixes"]["672"]
        assert r["suffix"] == card["tails"][key]
        assert r["hashes"]["1152"] == base["hashes"]["1152"]
        assert tuple(map(int, r["trace"])) == AGES
        assert tuple(map(int, r["hashes"])) == tuple(range(JOIN, LAST + 1, EVERY))
        assert tuple(map(int, r["losses"])) == tuple(range(JOIN + EVERY, LAST + 1, EVERY))
    matrix = {}
    for h in HISTORIES:
        matrix[h] = {}
        for s in COLUMNS:
            key = str(s)
            if h == "672" and s != SOURCE:
                row = card["records"][key]
            elif s == NEW:
                row = d["records"]["6301"][h]
            else:
                row = e["records"][key]["block" if h == "960" else h]
                assert row["tail"] == card["tails"][key]
            if h == "1152":
                assert row["suffix"] == card["tails"][key]
            cell = summary(row["trace"])
            assert cell == card["matrix"][h][key]
            assert cell["strong"] == (cell["mean"] >= 34.5 and cell["aligned"] >= 0.8 and cell["D"] > 0)
            matrix[h][s] = cell
    stats = compare(matrix)
    assert stats["leave_discovery_out"] == card["stats"]["leave_discovery_out"]
    assert {str(k): v for k, v in stats["differences"].items()} == card["stats"]["differences"]


def test_crossing_uses_first_scheduled_sample():
    trace = {str(i): {"corrected": {"groups": 34}} for i in AGES}
    trace["1632"]["corrected"]["groups"] = 100
    assert crossing(trace) is None
    for i in ("1920", "2208"):
        trace[i]["corrected"]["groups"] = 35
    assert crossing(trace) == 1920


def test_swaps_match_unmodified_trajectories():
    main = read(REPORT)
    swaps = read(Path("reports/bi_liquid_v68f_swaps.json"))
    assert all(main[k] == swaps[k] for k in ("prompts", "labels"))
    assert swaps["records"].keys() == main["records"].keys()
    for key, item in swaps["records"].items():
        trace = main["records"][key]["trace"]
        right = crossing(trace)
        if right is None:
            assert item is None
            continue
        assert item["steps"] == [right - EVERY, right]
        cells = item["cells"]
        assert set(cells) == {f"{s}.{code}" for s in (0, 1) for code in ("0000", "0010", "1101", "1111")}
        for side, step in enumerate(item["steps"]):
            own = cells[f"{side}." + str(side) * 4]
            ref = trace[str(step)]
            assert own["D"] == pytest.approx(ref["D"], abs=1e-6)
            assert own["aligned"] == ref["aligned"]
            assert all(own[k] == v for k, v in ref["corrected"].items())
