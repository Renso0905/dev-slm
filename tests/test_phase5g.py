"""Phase 5F counterexamples, all development or synthetic."""

import copy
import hashlib
import json
from collections import defaultdict

import pytest
import torch

from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import Pilot, initial
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW
from dev_slm.train.scenarios import advance_plan
from dev_slm.train.trainer import build_model_from_tier


def probes(skill, level):
    return list(cases(WorldGenerator(45), 0, 0, skill, level, None))


def test_crossed_destinations():
    groups = defaultdict(set)
    for p in probes(7, 0):
        if p.family != "function":
            continue
        facts = [r.text for r in p.request.book.records]
        # Keep every subject and relation, remove only relation destinations.
        stripped = tuple(r.rsplit(" ", 1)[0] if " is " in r else r for r in facts)
        groups[p.request.query, stripped].add(p.expected)
    assert sum(len(v) == 2 for v in groups.values()) >= 2


@pytest.mark.parametrize("level", [1, 2])
def test_name_cues(level):
    for p in probes(2, level):
        if p.family.startswith("binding_"):
            owners = {r.text.split()[0] for r in p.request.book.records}
            assert len(owners.intersection(p.request.query.split())) >= 2


def test_alias_cohort():
    pairs = [p for p in probes(2, 2) if p.variant.startswith("alias")]
    assert len(pairs) >= 2
    for p in pairs:
        owners = {r.text.split()[0] for r in p.request.book.records if " holds " in r.text}
        assert owners <= set(p.request.query.split())
        assert any(x.request.book == p.request.book and x.expected != p.expected for x in pairs)


def test_distance_cross():
    groups = defaultdict(set)
    for p in probes(3, 2):
        if p.family == "comparison":
            assert any(t.isdigit() for t in p.request.context.split())
            groups[("steps" in p.request.context, "Reports" in p.request.context)].add(p.expected)
    assert any(len(v) == 3 for v in groups.values())
    for unit in (True, False):
        assert any(len(v - {"unknown"}) == 2 for (steps, _), v in groups.items() if steps == unit)


def test_recovery_practice():
    state = initial()
    windows = []
    for u in range(1, 401):
        plan = advance_plan(state, "stalled")
        if u > 305:
            windows.extend(w for w in plan["windows"] if w["skill"] == 0)
    assert any(w["fallback"] for w in windows)
    assert any(not w["fallback"] and w["difficulty"] == 0 for w in windows)
    assert state["skills"][0]["difficulty"] == 0
    for u in range(401, 3053):
        advance_plan(state, "pass")
        if state["skills"][0]["difficulty"]:
            break
    assert state["skills"][0]["difficulty"] == 1


def fixture(root):
    model = build_model_from_tier("m3", Pilot().tier)
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1)
    run = model, opt, CooldownEMA(model, start_step=2442), None
    p = opt.adamw.param_groups[0]["params"][0]
    opt.adamw.state[p] = dict(step=31, exp_avg=torch.zeros_like(p), exp_avg_sq=torch.ones_like(p))
    state = initial()
    for u in range(1, 101):
        advance_plan(state, "none")
        telemetry.commit(root, state, "simulation", dict(physical=32768))
        if u == 31:
            rt.save(root, state, run, {}, "fixture", dict(update=u))
    return state, run


def corrupt(raw, cursor, kind):
    branch = raw["adamw"]
    if kind == "setting":
        branch["param_groups"][0]["weight_decay"] = 0.0
    elif kind == "missing":
        branch["state"].clear()
    elif kind == "step":
        next(iter(branch["state"].values()))["step"] = 1
    elif kind == "grade":
        cursor["skills"][0]["difficulty"] = 1
    elif kind == "history":
        cursor["skills"][0]["history"].clear()
    else:
        cursor["skills"][0]["exposures"]["0"] += 1


@pytest.mark.parametrize("kind", ["setting", "missing", "step", "grade", "history", "exposure"])
def test_save_drift(tmp_path, kind):
    state, run = fixture(tmp_path)
    path = tmp_path / "latest.json"
    previous = path.read_bytes()
    raw = run[1].state_dict()
    corrupt(raw, state, kind)
    run[1].load_state_dict(raw)
    with pytest.raises(ValueError):
        rt.save(tmp_path, state, run, {}, "fixture", dict(update=100))
    assert path.read_bytes() == previous
    assert rt.resume(tmp_path, run, {}, "fixture")[0]["update"] == 31


def test_resume_drift(tmp_path):
    state, run = fixture(tmp_path)
    rt.save(tmp_path, state, run, {}, "fixture", dict(update=100))
    path = tmp_path / "latest.json"
    pointer = json.loads(path.read_bytes())
    original = torch.load(tmp_path / (pointer["sha256"] + ".pt"), map_location="cpu", weights_only=False)
    for kind in ("setting", "missing", "step", "grade", "history", "exposure"):
        data = copy.deepcopy(original)
        corrupt(data["optimizer"], data["cursor"], kind)
        tmp = tmp_path / "test.tmp"
        torch.save(data, tmp)
        pointer["sha256"] = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(tmp_path / (pointer["sha256"] + ".pt"))
        path.write_text(json.dumps(pointer))
        with pytest.raises(ValueError):
            rt.resume(tmp_path, run, {}, "fixture")


def test_live_schedule_and_active_slots(tmp_path):
    from dev_slm.train.numerics import check_groups, expected_slots
    from dev_slm.train.optim import WSDSchedule

    model = build_model_from_tier("m3", Pilot().tier)
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1)
    schedule = WSDSchedule(3052, 153, 610)
    run = model, opt, CooldownEMA(model, start_step=2442), schedule
    for u in (1, 31, 153, 2442, 2443, 2444, 3052):
        opt.set_lr_multiplier(schedule.lr_multiplier(u - 1))
        check_groups(run, u, opt.state_dict(), live=True)
        opt.muon.param_groups[0]["lr"] *= 0.5
        with pytest.raises(ValueError, match="settings"):
            check_groups(run, u, opt.state_dict(), live=True)
    slot = opt.adamw.param_groups[0]["params"][0]
    prior = {"muon/0": 13, "adamw/0": 5}
    slot.grad = torch.zeros_like(slot)
    assert expected_slots(opt, prior) == {"muon/0": 13, "adamw/0": 6}
    slot.grad = None
    assert expected_slots(opt, prior) == prior
    s = initial()
    for _ in range(31):
        advance_plan(s, "none")
        from dev_slm.train.development import SOURCES

        u = s["update"]
        targets = {k: 100 * u for k in SOURCES}
        counters = dict(
            update=u,
            controller=telemetry.controller_digest(s),
            slots={},
            revision="fixture",
            scored=[900 * u] * 4,
            by_source=targets,
            weights=rt._fingerprint(model),
        )
        metrics = dict(physical=32768)
        if u in (25, 31):
            metrics.update(dict.fromkeys(telemetry.HEADS, 900 * u))
            metrics.update({"targets_" + k: v for k, v in targets.items()})
        if u == 31:
            counters["best"] = 7.5
            metrics.update(vocabulary_loss=7.5, validation_targets=50, relative_change_pct=0)
        telemetry.commit(
            tmp_path, s, "live", metrics, counters=counters, reductions=([900] * 4, dict.fromkeys(SOURCES, 100))
        )
    opt.set_lr_multiplier(schedule.lr_multiplier(30))
    rt.save(tmp_path, s, run, {}, "fixture", counters)
    assert rt.resume(tmp_path, run, {}, "fixture") == (s, counters)


def test_symbol_recovery_swaps():
    import re

    from dev_slm.data.events import scene
    from dev_slm.tokenizer import DevelopmentalTokenizer

    tok = DevelopmentalTokenizer.train(["kite lamp drum wagon red blue white tag."] * 40, vocab_size=768)
    sizes = set()
    chosen = set()
    for j in range(64):
        w = dict(
            id=j + 1,
            cursor=j,
            skill=0,
            layout="prefix_lm" if j % 2 else "causal_ntp",
            source="naming",
            difficulty=0,
            memory=False,
            retrieval=5,
            delivered="recovery",
        )
        a, b = scene(w, tok), scene(w, tok, edit="symbol")

        def cards_at_decision(case):
            line = next(s for s in case.text.splitlines() if "same card," in s)
            return re.findall(r'(\w+) wrote "([bfgk ]+)"', line)

        cards = cards_at_decision(a)
        assert len(cards) == 2 and cards[0][1][:-1] == cards[1][1][:-1]
        assert cards_at_decision(b) == cards
        assert a.events[0].answer != b.events[0].answer
        for case in (a, b):
            who = re.search(r"same card, (\w+) repeated", case.text)[1]
            assert tok.decode(list(case.events[0].answer)).strip() == dict(cards)[who]
            sizes.add(len(dict(cards)[who].split()))
            if case is a:
                chosen.add(who == cards[0][0])
    assert sizes == {1, 2, 3, 4} and chosen == {False, True}
