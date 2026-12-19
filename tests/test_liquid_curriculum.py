"""Contracts for the disposable, fixed 2M screens."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import experiment, gates
from dev_slm_liquid.curriculum import SCENES, encode_trial, fit, state_view, trial, window_state
from dev_slm_liquid.model import scratch
from dev_slm_liquid.session import Record, Session


@pytest.fixture(scope="module")
def tok():
    text = [trial(1, i).prompt() for i in range(32)]
    return DevelopmentalTokenizer.train(text * 2, vocab_size=512, min_frequency=2)


def test_visible_choices_precede_goals_and_stop_at_reader_delimiter(tok):
    for i in range(16):
        e = trial(1, i)
        assert sorted(r.lit for r in e.history) == [False, True]
        assert all(not r.demonstration and r.text() in e.prompt() for r in e.history)
        assert next(r.button for r in e.history if r.lit) == e.correct
        assert e.correct != trial(1, i ^ 1).correct
        ids, targets = encode_trial(tok, e)
        n = len(tok.encode(e.prompt()))
        assert ids[n : n + 4].tolist() == list(tok.reg_ids)
        assert (targets[n - 1 : n + 3] == -100).all()
        for ahead in range(1, 5):
            assert (targets[n - ahead : n, ahead - 1] == -100).all()
        assert targets[n + 3 : -1, 0].tolist() == tok.encode(" " + e.correct + "\n")
        assert targets[-2, 0] == tok.token_to_id("\n")
    with pytest.raises(ValueError, match="development"):
        encode_trial(tok, trial(1, 0, "development"))


def test_counterfactual_pairs_preclude_visible_renewal_shortcuts():
    rows = [trial(2, i, "development") for i in range(24)]
    assert Counter(e.scene for e in rows) == dict.fromkeys(SCENES, 8)
    gaps = set()
    for i, e in enumerate(rows):
        a = e.history[0].panel
        if e.scene == "noise":
            assert [r.lit for r in e.history[-3:]] == [False, True, True]
            continue
        gaps.add(sum(r.panel != a for r in e.history))
        assert all(r.panel != a for r in e.history[-6:])
        assert "The indicator" not in e.prompt(reset=True)
        if e.scene == "renewal":
            twin = rows[i ^ 1]
            assert e.panel == a and e.options == twin.options and e.correct != twin.correct
            assert e.prompt() == twin.prompt()
        else:
            assert e.panel != a and e.correct != next(r.button for r in e.history[:2] if r.lit)
            assert all(
                r.lit == (r.button == e.correct) for r in e.history if r.panel == e.panel and r.device == e.device
            )
    assert gaps == {7, 8, 9, 10}


def test_original_screen_queries_demonstrated_valve_and_hides_a(tok, monkeypatch):
    prompts = []

    class Spy:
        def __init__(self, *args, **kwargs):
            self.bank = SimpleNamespace(slots={}, probe=None)

        def observe(self, record):
            pass

        def answer(self, scope, manager, prompt, **kwargs):
            prompts.append(prompt)
            return dict(free="", searches=0, scores=[0, 1])

    monkeypatch.setattr(experiment, "Session", Spy)
    experiment.family(None, tok, 2)
    a, b, *_ = experiment.observations(2, "development")
    assert f"{a} panel. At the valve," in prompts[0]
    assert prompts[4].startswith(a + " panel.") and f"{a} panel. At the valve," in prompts[4]
    assert prompts[6].count(f"{b} panel.") == 6
    assert prompts[6].count(f"{a} panel.") == 2


@pytest.mark.parametrize("arm", ["BLC", "BACA"])
def test_window_matches_session_and_state_is_causal(tok, arm):
    m = scratch(arm)
    for i in (0, 2, 4):
        e = trial(2, i, "development")
        s = Session(m, tok, e.scope)
        for j, reading in enumerate(e.history):
            s.observe(Record(e.scope, str(j), "log", 1, reading))
        if arm == "BACA":
            from dev_slm_liquid.scan import cue_key

            key = cue_key(m, [t for t in tok.encode(e.panel) if t >= 16])
            selected, h = s.bank.read(key, soft=True)
            if i == 4:
                assert selected != s.bank.active
        else:
            h = s.bank.current.h
        torch.testing.assert_close(window_state(m, tok, e), h, atol=1e-5, rtol=1e-5)
    e = trial(2, 4)
    x = encode_trial(tok, e)[0][None]
    view = state_view(m, tok, [e], x)
    start = len(tok.encode(e.context()))
    assert m.frozen_h is None and not view.frozen_h[:, :start].any()
    assert view.frozen_h[:, start:].abs().sum() > 0
    with torch.no_grad():
        m.cell.O.weight.normal_(std=0.01)
        old = m.forward_hidden(x, num_loops=2)[0]
        changed = view.forward_hidden(x, num_loops=2)[0]
    torch.testing.assert_close(old[:, :start], changed[:, :start])
    assert not torch.equal(old[:, -1], changed[:, -1])


def test_strict_thresholds_and_matched_budget():
    assert not gates.acquired(gates.score(["correct"] * 19 + ["invalid"]))
    assert not gates.acquired(gates.score(["correct"] * 9 + ["wrong_choice"]))
    assert gates.acquired(gates.score(["correct"] * 20 + ["invalid"]))
    a = dict(stream="x", positions=100, ntp_targets=80)
    for field in a:
        with pytest.raises(ValueError):
            gates.matched(dict(a=a, b=dict(a, **{field: 1})))


def test_no_switch_training_after_failed_acquisition(tok, monkeypatch):
    calls = []

    def fake_fit(tok, arm, rotate, *args, **kwargs):
        calls.append((arm, rotate))
        return None, dict(stream="a", positions=1, ntp_targets=1)

    monkeypatch.setattr(gates, "fit", fake_fit)
    monkeypatch.setattr(gates, "screen", lambda *a: {"visible": dict(valid=1, accuracy=0.5, ranked=1)})
    report = gates.run(tok, "cpu")
    assert calls == [("U", False), ("U", True)] and "gate2" not in report


@pytest.mark.parametrize("arm", ["BLC", "BACA"])
def test_clean_swap_only_changes_real_state(tok, monkeypatch, arm):
    m = scratch(arm)
    seen = []

    def answer(self, scope, manager, prompt, **kwargs):
        assert not self.journal and not self.bank.slots
        seen.append((prompt, self.model.frozen_h))
        return dict(free=kwargs["options"][len(seen) % 2])

    monkeypatch.setattr(Session, "answer", answer)
    result = gates.state_check(m, tok, 1)
    assert result["passed"] and result["missing"] == 0
    assert seen[0][0] == seen[1][0] and "The indicator" not in seen[0][0]
    assert not torch.equal(seen[0][1], seen[1][1]) and m.frozen_h is None


@pytest.mark.gpu
def test_matched_gpu_update_preserves_common_parent(tok):
    parent, _ = fit(tok, "U", False, "cuda", 1, 2)
    before = _fingerprint(parent)
    results = {}
    for arm in ("U", "BLC", "BACA"):
        m, results[arm] = fit(tok, arm, False, "cuda", 2, 6, backbone=parent)
        assert m.counts()["inference_total"] < 2_000_000
        if m.cell:
            assert m.cell.O.weight.norm() > 0 and m.cell.P.weight.grad.norm() > 0
    gates.matched(results)
    assert before == _fingerprint(parent)


@pytest.mark.parametrize("flips,anchor_expected", [(0.80, True), (0.81, False)])
def test_tied_gate_one_and_single_planned_followup(tok, monkeypatch, flips, anchor_expected):
    calls = []

    def fake_fit(tok, arm, rotate, *args, **kwargs):
        calls.append((arm, rotate, kwargs.get("design")))
        model = SimpleNamespace(cfg=SimpleNamespace(tier="U-ROT" if rotate else "U"), cell=arm != "U")
        return model, dict(stream="x", positions=20, ntp_targets=15, curve=[dict(loss=1), dict(loss=0.5)])

    def screen(model, tok, gate, count):
        return dict(visible=dict(accuracy=1, valid=1), renewal=dict(accuracy=0.5), noise=dict(accuracy=1))

    monkeypatch.setattr(gates, "fit", fake_fit)
    monkeypatch.setattr(gates, "screen", screen)
    monkeypatch.setattr(gates, "state_check", lambda *a: dict(flip_rate=flips))
    result = gates.run(tok, "cpu")
    assert result["rotate"] is False
    assert calls[2:5] == [(a, False, None) for a in ("U", "BLC", "BACA")]
    assert result["gate2_directions"]["u_at_chance"] and not result["gate2_directions"]["baca_above_blc_renewal"]
    assert ("condition_anchor" in result) is anchor_expected
    if anchor_expected:
        assert calls[5:] == [("BACA", False, gates.Architecture(condition_anchor=True))]
    else:
        assert len(calls) == 5
