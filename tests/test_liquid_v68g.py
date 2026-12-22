"""Prospective v6.8G rules, stream identity and matched optimizer restoration."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_rescue import EVERY
from dev_slm_liquid.v68b_train import LAST
from dev_slm_liquid.v68d_train import TARGETS, prepare_state
from dev_slm_liquid.v68e_eval import AGES
from dev_slm_liquid.v68e_train import SEED
from dev_slm_liquid.v68f_train import HISTORIES, JOIN, moments
from dev_slm_liquid.v68g_eval import compare, outcome
from dev_slm_liquid.v68g_train import LOCK, TAILS, combine, frozen, validate


def trace(first=2112):
    def row(i):
        scored = dict(groups=35 if i >= first else 0)
        return dict(
            corrected=scored, native=scored, reversed=scored, aligned=0.8, D=0.001, reassigned=dict(corrected=scored)
        )

    return {str(i): row(i) for i in AGES}


def test_frozen_design_matches_archive():
    plan = frozen()
    ref = read(Path("reports/bi_liquid_v68f.json"))
    assert plan["excluded_v68f_suffix_sha256"] == ref["tails"]
    assert all(ref[k] == v for k, v in plan["frozen_panel_reference"].items())
    assert tuple(map(int, plan["candidates"])) == TAILS == (680701, 680702, 680703, 680704)
    assert len(set(ref["tails"].values()) | {v["suffix_sha256"] for v in plan["candidates"].values()}) == 9
    assert {h: p["batch_sha256"] for h, p in plan["histories"].items()} == ref["prefixes"]
    assert len({v for p in plan["histories"].values() for v in p["planned_trajectory_sha256"].values()}) == 12
    assert [plan["evaluation"]["baseline"], *plan["evaluation"]["late"]] == list(AGES)


def test_absolute_batches_and_manifest():
    prefix = torch.full((JOIN,), -1)
    data = combine(prefix, torch.arange(LAST))
    assert torch.equal(data[:JOIN], prefix) and torch.equal(data[JOIN:], torch.arange(JOIN, LAST))
    with pytest.raises(ValueError):
        combine(prefix[:-1], data)
    plan = frozen()
    for h in HISTORIES:
        row = plan["histories"][h]
        for s in TAILS:
            hashes = {str(n): "fp" for n in range(JOIN, LAST + 1, EVERY)}
            hashes[str(JOIN)] = row["archived_model_fingerprint"]
            info = dict(
                seed=SEED,
                tail=s,
                fork=JOIN,
                targets=TARGETS,
                prefix=row["batch_sha256"],
                suffix=plan["candidates"][str(s)]["suffix_sha256"],
                full=row["planned_trajectory_sha256"][str(s)],
                hashes=hashes,
                losses={str(n): 0 for n in range(JOIN + EVERY, LAST + 1, EVERY)},
                moments="m",
            )
            validate(info, plan, h, s, "m")
            for key in ("moments", "prefix", "suffix", "full", "tail", "targets", "losses"):
                with pytest.raises(ValueError):
                    validate({**info, key: {}}, plan, h, s, "m")
            with pytest.raises(ValueError):
                validate(info, plan, "960" if h == "672" else "672", s, "m")


def test_fork_moments_and_counters():
    core = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(core.parameters())
    core(torch.ones(2)).sum().backward()
    opt.step()
    state = deepcopy(opt.state_dict())
    for slot in state["state"].values():
        slot["step"].fill_(JOIN)
    opt.load_state_dict(prepare_state(core, state, str(JOIN)))
    assert moments(opt.state_dict()) == moments(state)
    opt.step()
    assert moments(opt.state_dict()) != moments(state)
    with pytest.raises(ValueError, match="counters"):
        prepare_state(core, opt.state_dict(), str(JOIN))


@pytest.mark.parametrize("age", ["2208", "2304"])
def test_every_condition_required_twice(age):
    for key, bad in (("corrected", dict(groups=34)), ("aligned", 0.79999), ("D", 0)):
        rows = trace()
        rows[age][key] = bad
        assert not outcome(rows)["presence"]
    rows = trace()
    del rows[age]
    with pytest.raises(ValueError):
        outcome(rows)


def test_onset_includes_baseline_but_strength_does_not():
    assert outcome(trace(1632))["first_ge35"] == 1632
    assert outcome(trace(2400))["first_ge35"] is None
    for age in AGES:
        result = outcome(trace(age))
        assert result["presence"] == (age <= 2208)
        assert result["delayed"] == (age in (2112, 2208))
        assert result["strong"] == (age <= 1728)
    rows = trace(1728)
    rows["1728"]["corrected"]["groups"] = 32
    assert outcome(rows)["strong"]
    rows["1728"]["corrected"]["groups"] = 31
    assert not outcome(rows)["strong"]


def test_stream_level_rules_and_shared_pass():
    matrix = {h: {s: outcome(trace(2400)) for s in TAILS} for h in HISTORIES}
    for s in TAILS[:3]:
        matrix["672"][s] = outcome(trace())
    stats = compare(matrix)
    assert stats["late_repeat"] and stats["delayed_advantage"]
    assert stats["paired"]["960"]["ties"] == 1
    matrix["960"][TAILS[0]] = outcome(trace(1728))
    matrix["960"][TAILS[3]] = outcome(trace())
    stats = compare(matrix)
    assert stats["late_repeat"] and not stats["delayed_advantage"]
    pair = stats["paired"]["960"]
    assert (pair["wins"], pair["ties"], pair["losses"], pair["rate_difference"]) == (2, 1, 1, 0.25)
    assert pair["streams"][TAILS[0]]["mean"] == -20
    matrix["672"][TAILS[1]] = outcome(trace(2400))
    assert not compare(matrix)["late_repeat"]
    matrix["672"].pop(TAILS[2])
    with pytest.raises(ValueError):
        compare(matrix)


def test_archived_prospective_results_and_paired_decisions():
    plan = frozen()
    report = read(Path("reports/bi_liquid_v68g.json"))
    assert report["plan_sha256"] == LOCK
    assert all(report[k] == v for k, v in plan["frozen_panel_reference"].items())
    assert set(report["records"]) == set(HISTORIES)
    assert len({fork["moments"] for fork in report["forks"].values()}) == 3
    prior = read(Path("reports/bi_liquid_v68f.json"))
    assert {v["moments"] for v in prior["records"].values()} == {report["forks"]["672"]["moments"]}
    for device in ("cpu", "cuda"):
        assert len({fork[device] for fork in report["forks"].values()}) == 1
    matrix = {}
    for h, row in report["records"].items():
        assert set(row) == set(map(str, TAILS))
        matrix[h] = {}
        for s, info in row.items():
            validate(info, plan, h, int(s), report["forks"][h]["moments"])
            result = outcome(info["trace"])
            assert result == report["matrix"][h][s]
            matrix[h][int(s)] = result
            for obs in info["trace"].values():
                assert 0 <= obs["flips"] <= 1 and 0 <= obs["ordered"] <= 1
                for readout in ("native", "corrected", "reversed"):
                    hit = obs[readout]
                    assert 0 <= 8 * hit["groups"] <= 2 * hit["pairs"] <= hit["words"] <= 2400
    assert json.loads(json.dumps(compare(matrix))) == report["stats"]
