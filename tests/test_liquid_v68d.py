"""Bi-Liquid BACA v6.8D fork identity, budget and isolated optimizer interventions."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_liquid_v68c import fixture

from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_rescue import EVERY
from dev_slm_liquid.v68b_train import BATCH, LAST, NEW, SEEDS, START, STEPS, WIDTH
from dev_slm_liquid.v68c_train import named_state
from dev_slm_liquid.v68d_eval import AGES, validate
from dev_slm_liquid.v68d_train import FORKS, PRIOR, RESET, TARGETS, jobs, offset, prepare_state


def test_first_moment_reset_preserves_adaptive_scale_and_clock():
    core, source = fixture(3)
    saved = deepcopy(source)
    changed = prepare_state(core, source, RESET)
    kept = prepare_state(core, source, str(START))
    assert kept["param_groups"] == changed["param_groups"] == source["param_groups"]
    for key, item in named_state(core, saved).items():
        reset = named_state(core, changed)[key]
        assert not reset["exp_avg"].any()
        assert torch.equal(reset["exp_avg_sq"], item["exp_avg_sq"])
        assert int(reset["step"]) == START
        for name in item:
            assert torch.equal(named_state(core, kept)[key][name], item[name])
            assert torch.equal(named_state(core, source)[key][name], item[name])
    with pytest.raises(ValueError, match="counters"):
        prepare_state(core, source, "192")
    with pytest.raises(ValueError, match="Invalid fork"):
        prepare_state(core, source, "1343")
    initial = torch.optim.AdamW(core.parameters()).state_dict()
    assert prepare_state(core, initial, "0")["state"] == {}
    with pytest.raises(ValueError, match="counters"):
        prepare_state(core, initial, RESET)


def test_absolute_suffix_offsets_preserve_budget_and_shared_batches():
    streams = {s: torch.arange(LAST) + s * LAST for s in (*SEEDS, NEW)}
    assert {offset(t) for _, t in jobs()} == set(FORKS)
    assert len(set(jobs())) == 16
    for seed, tag in jobs():
        n = offset(tag)
        record = dict(
            seed=seed,
            tag=tag,
            fork=n,
            targets=TARGETS,
            prefix=digest(streams[seed][:n]),
            suffix=digest(streams[NEW][n:]),
            hashes={str(i): i for i in (*range(n, START, EVERY), *STEPS)},
            losses={str(i): 0 for i in range(n + EVERY, LAST + 1, EVERY)},
        )
        old = {str(n): n}
        validate(record, seed, tag, streams, old)
        for k, v in dict(targets=TARGETS - 1, suffix=digest(streams[NEW][: LAST - n].flip(0)), losses={}).items():
            with pytest.raises(ValueError):
                validate({**record, k: v}, seed, tag, streams, old)
    assert TARGETS == LAST * BATCH * (WIDTH - 1) == 4349952
    assert (2 * START + sum(LAST - offset(tag) for _, tag in jobs())) * BATCH * (WIDTH - 1) == 51836928


def test_archived_divergence_grid_and_replayed_controls():
    card = read(Path("reports/bi_liquid_v68d.json"))
    prior = read(PRIOR)
    assert all(card[k] == prior[k] for k in ("stream", "prompts", "labels", "reassigned"))
    runs = card["records"]
    assert {(int(s), k) for s, arms in runs.items() for k in arms} == set(jobs())
    assert sum(len(v["trace"]) for arms in runs.values() for v in arms.values()) == 274
    for seed, tag in jobs():
        n = offset(tag)
        r = runs[str(seed)][tag]
        assert (r["seed"], r["fork"], r["targets"]) == (seed, n, TARGETS)
        assert r["suffix"] == runs["6301"][tag]["suffix"]
        assert tuple(map(int, r["trace"])) == tuple(range(n, LAST + 1, EVERY))
        assert tuple(map(int, r["hashes"])) == (*range(n, START, EVERY), *STEPS)
        for step, row in r["trace"].items():
            assert ("first" in row) == (int(step) >= START)
            for mode in ("corrected", "native", "reversed"):
                v = row[mode]
                assert 0 <= v["groups"] * 8 <= v["pairs"] * 2 <= v["words"] <= 2400
        ref = prior["records"][str(seed)]["preserved"]
        if tag == str(START):
            assert r["hashes"] == ref["hashes"] and r["losses"] == ref["losses"]
            for age in map(str, AGES):
                assert all(r["trace"][age][k] == v for k, v in ref["trace"][age].items())
        if tag == RESET:
            assert r["hashes"]["1344"] == ref["hashes"]["1344"]
            assert r["hashes"]["1348"] != ref["hashes"]["1348"]
            assert r["suffix"] == runs[str(seed)][str(START)]["suffix"]


def test_uninterrupted_repeat_and_crossed_controls():
    card = read(Path("reports/bi_liquid_v68d.json"))
    confirm = read(Path("reports/bi_liquid_v68d_confirm.json"))
    arms = card["records"]["6301"]
    assert confirm["prompts"] == card["prompts"] != confirm["extra"]
    assert tuple(map(int, confirm["fine"])) == tuple(range(1632, 1729, 4))
    for k in ("1632", "1728"):
        for metric in ("D", "native", "aligned", "corrected"):
            assert confirm["fine"][k][metric] == arms["960"]["trace"][k][metric]
    swaps, parts = confirm["swaps"], confirm["parts"]
    for side, age in enumerate(("1632", "1728")):
        ref = confirm["fine"][age]
        own = swaps[f"{side}." + str(side) * 4]
        assert own["D"] == ref["D"] and own["groups"] == ref["corrected"]["groups"]
        for base, key in enumerate(("0010", "1101")):
            block = parts[f"{side}.{base}.all"]
            cell = swaps[f"{side}.{key}"]
            assert block["D"] == pytest.approx(cell["D"], abs=1e-6)
            assert all(block[k] == cell[k] for k in ("words", "pairs", "groups"))
    assert parts["0.0.first"]["D"] == confirm["fine"]["1728"]["first"]
    assert parts["0.1.first"]["D"] == confirm["fine"]["1728"]["restore_first"]
    for tag, key in (("960", "1.1111"), ("1152", "0.0000")):
        endpoint = arms[tag]["trace"]["2304"]
        cross = confirm["cross"][key]
        assert cross["D"] == endpoint["D"]
        assert all(cross[k] == v for k, v in endpoint["corrected"].items())
    assert confirm["end"]["natural"] == arms["960"]["trace"]["2304"]["native"]


def test_fixed_gate_has_matching_native_controls():
    card = read(Path("reports/bi_liquid_v68d.json"))
    gate = read(Path("reports/bi_liquid_v68d_gate.json"))
    assert gate["prompts"] == card["prompts"] and gate["reassigned"] == card["reassigned"]
    for seed, tag in jobs():
        end = card["records"][str(seed)][tag]["trace"]["2304"]
        record = gate["records"][f"{seed}.{tag}"]
        for k, ref in (("held", end), ("reassigned", end["reassigned"])):
            assert all(record["native"][k][name] == v for name, v in ref["native"].items())
            for mode in ("native", "gated"):
                row = record[mode][k]
                assert sum(row["by_alphabet"]) == row["groups"]
                assert 0 <= row["groups"] * 8 <= row["pairs"] * 2 <= row["words"] <= 2400
