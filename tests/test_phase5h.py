"""Development-only counterexamples and synthetic publication boundaries."""

import copy
import hashlib
import json

import pytest
import torch

from dev_slm.data.events import scene
from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval.development_review import cases
from dev_slm.eval.generalization import _fingerprint
from dev_slm.eval.world_probes import probes
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import development_runtime as rt
from dev_slm.train import telemetry
from dev_slm.train.development import SOURCES, Pilot, initial
from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule
from dev_slm.train.scenarios import advance_plan
from dev_slm.train.trainer import build_model_from_tier


@pytest.mark.parametrize(
    "i,family", [(8, "goal_use"), (9, "bridge"), (11, "containment"), (6, "links_2"), (7, "function")]
)
def test_changed_request_same_read(i, family):
    g = WorldGenerator(1701)
    for d in range(3):
        name = "links_3" if i == 6 and d else family
        group = [p for p in cases(g, 0, 2, i, d, None) if p.family == name and p.condition == "supplied"]
        assert any(
            a.request.book == b.request.book
            and a.request.context == b.request.context
            and a.request.query != b.request.query
            and a.expected != b.expected
            for a in group
            for b in group
        )
    if i == 8:
        assert any(p.family == family for p in probes(g, 0, 2, diagnostics=False))


def test_context_consequence():
    tok = DevelopmentalTokenizer.train(["kite lamp drum wagon red blue white label tag name."] * 40, vocab_size=768)
    for d in range(3):
        w = dict(
            id=21, skill=8, source="actions", difficulty=d, layout="causal_ntp", memory=True, retrieval=3, cursor=1
        )
        a, b = scene(w, tok), scene(w, tok, edit="goal")
        assert a.book == b.book and [e.answer for e in a.events] == [e.answer for e in b.events]
        for x in (a, b):
            goal = x.structure["attempts"][2]
            chimes = [line for line in x.text.splitlines() if "A chime marked" in line]
            assert len(chimes) == 2
            for line, event in zip(chimes, x.events[:2], strict=True):
                assert ("It rang." in line) == (tok.decode(list(event.answer)) != ("red", "blue")[goal])


def test_expanded_retest():
    from dev_slm.eval.development_review import retest

    calls = []

    def sample(n, stream):
        calls.append((n, stream))
        return [54 if n == 64 else 912, n]

    from dev_slm.train.development import count, retention_total

    data = retest([973, 1024], sample)
    assert retention_total(count(973, 1024), data) == count(966, 1024)
    assert retention_total(count(973, 1024), {"screen": [54, 64]}) == count(0, 0)
    assert retest([973, 1024], lambda n, s: [61, n]) == {"screen": [61, 64]}
    assert len(calls) == 2 and calls[0][1] != calls[1][1]


def fixture(root, stop):
    model = build_model_from_tier("m3", Pilot().tier)
    opt = HybridMuonAdamW(model, lr=0.001, weight_decay=0.1)
    sched = WSDSchedule(3052, 153, 610)
    run = model, opt, CooldownEMA(model, start_step=2442), sched
    state = initial()
    c = dict(update=0, revision="fixture")
    rt.save(root, state, run, {}, "fixture", c)
    for u in range(1, stop + 1):
        previous = c.get("by_source", {})
        advance_plan(state, "none")
        opt.set_lr_multiplier(sched.lr_multiplier(u - 1))
        c.update(
            update=u,
            weights=_fingerprint(model),
            slots={},
            controller=telemetry.controller_digest(state),
            scored=[30000 * u, 29900 * u, 29800 * u, 29700 * u],
            by_source={k: state["used"][j] * 900 for j, k in enumerate(SOURCES)},
        )
        c["by_source"]["english"] += 1200 * u
        m = {}
        if u == 31:
            c["best"] = 7.5
            m.update(vocabulary_loss=7.5, validation_targets=100, relative_change_pct=0)
        if u in (25, 31):
            m.update(
                physical=32768,
                **dict(zip(("ntp_targets", "mtp2_targets", "mtp3_targets", "mtp4_targets"), c["scored"])),
                **{"targets_" + k: v for k, v in c["by_source"].items()},
            )
        sources = {k: v - previous.get(k, 0) for k, v in c["by_source"].items()}
        telemetry.commit(root, state, "live", m, counters=c, reductions=([30000, 29900, 29800, 29700], sources))
    return state, run, c


def damage(c, weights, kind):
    if kind == "weight":
        next(iter(weights.values())).view(-1)[0].add_(0.25)
    elif kind == "source":
        c["by_source"]["english"] -= 1
        c["by_source"]["dialogue"] += 1
    elif kind in ("best", "positive"):
        c["best"] = 0 if kind == "best" else 7.6
    elif kind == "extra":
        c["clipped"] = 7
    else:
        c["scored"][int(kind)] = 0


FAULTS = ("weight", "source", "best", "positive", "extra", "0", "1", "2", "3")


@pytest.mark.parametrize("kind", FAULTS)
def test_pointer(tmp_path, kind):
    state, run, c = fixture(tmp_path, 31)
    path = tmp_path / "latest.json"
    before = path.read_bytes()
    damage(c, run[0].state_dict(), kind)
    with pytest.raises(ValueError):
        rt.save(tmp_path, state, run, {}, "fixture", c)
    assert path.read_bytes() == before
    assert rt.resume(tmp_path, run, {}, "fixture")[0]["update"] == 0


def test_rehashed_load_before_mutation(tmp_path):
    state, run, c = fixture(tmp_path, 33)
    rt.save(tmp_path, state, run, {}, "fixture", c, authorized_stop=True)
    path = tmp_path / "latest.json"
    clean = path.read_bytes()
    ptr = json.loads(clean)
    saved = torch.load(tmp_path / (ptr["sha256"] + ".pt"), map_location="cpu", weights_only=False)
    next(iter(run[0].state_dict().values())).view(-1)[0].add_(0.125)
    before = _fingerprint(run[0])
    for kind in (*FAULTS, "digest"):
        data = copy.deepcopy(saved)
        if kind == "digest":
            data["model_hash"] = "0" * 64
        else:
            damage(data["counters"], data["model"], kind)
        temp = tmp_path / "test.tmp"
        torch.save(data, temp)
        ptr["sha256"] = hashlib.sha256(temp.read_bytes()).hexdigest()
        temp.replace(tmp_path / (ptr["sha256"] + ".pt"))
        path.write_text(json.dumps(ptr))
        with pytest.raises(ValueError):
            rt.resume(tmp_path, run, {}, "fixture")
        assert _fingerprint(run[0]) == before
    path.write_bytes(clean)
    assert rt.resume(tmp_path, run, {}, "fixture") == (state, c)
    assert _fingerprint(run[0]) == c["weights"]


@pytest.mark.parametrize(
    "extra,reason", [(None, "provisional"), ([912, 960], "first_pass"), ([801, 960], "below_threshold")]
)
def test_staged_global_gate(extra, reason):
    from dev_slm.train.development import apply_review, count, ticket

    state = initial()
    state["update"] = 100
    state["skills"][5]["baselines"] = [dict(difficulty=0, score=count(973, 1024))]
    t = ticket(state, "fixture")
    r = {"symbols": dict(families=64, names=[52, 64], wording=[45, 64])}
    sample = dict(screen=[54, 64], extra=extra)
    apply_review(state, dict(**t, results=r, retention={"5/0": sample}), "fixture")
    assert state["skills"][0]["reason"] == reason
    assert state["skills"][0]["misses"] == int(reason == "below_threshold")
    assert state["reviews"][0]["retention"]["5/0"] == sample


def test_wrong_reduction_or_loss_history(tmp_path):
    fixture(tmp_path, 31)
    path = tmp_path / "events.jsonl"
    lines = path.read_bytes().splitlines()
    for key, val in (
        ("mtp3_targets", 1),
        ("targets_replay", 1),
        ("vocabulary_loss", 0),
        ("relative_change_pct", 1),
        ("validation_targets", 0),
    ):
        row = json.loads(lines[-1])
        row["metrics"][key] = val
        path.write_bytes(b"\n".join([*lines[:-1], json.dumps(row).encode(), b""]))
        with pytest.raises(ValueError):
            telemetry.evidence(tmp_path, 31)
    with pytest.raises(ValueError):
        telemetry.ledger({}, [3, 2, 1, 0], dict.fromkeys(SOURCES, 1))


def test_joint_primary_is_required():
    from dev_slm.eval.transfer_metrics import SHORTCUTS, _primary
    from dev_slm.eval.world_probes import GOAL_EDITS, PRIMARY

    row = dict(correct=True, shortcuts=dict.fromkeys(SHORTCUTS, False))
    operational = dict.fromkeys(PRIMARY, row)
    fixed = {f"{k}_{i}": dict(row) for k in GOAL_EDITS for i in (0, 1)}
    group = {("d", 0): dict(primary=operational, goal_use=fixed)}
    assert _primary(group, 1, 10)["macro_complete"] == 1
    fixed["rule_1"]["correct"] = False
    assert _primary(group, 1, 10)["macro_complete"] == 0
    del fixed["rule_1"]
    with pytest.raises(ValueError):
        _primary(group, 1, 10)


def test_local_chain_snapshot(monkeypatch):
    from dev_slm.data import leakage_filter, worlds
    from dev_slm.memory.library import MemoryManager

    def deny():
        pytest.fail("Dynamic external lookup")

    monkeypatch.setattr(leakage_filter, "load_held_out_chains", deny)
    assert worlds.FILTER.chains is leakage_filter.HELD_OUT_CHAIN_SPECS
    tok = DevelopmentalTokenizer.train(["blue white label."] * 40, vocab_size=768)
    with MemoryManager(tok) as manager:
        assert manager.filter.chains is leakage_filter.HELD_OUT_CHAIN_SPECS
        assert len(manager.filter.chains) == 53
