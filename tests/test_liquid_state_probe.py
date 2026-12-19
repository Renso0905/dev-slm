"""Contracts for independent frozen-model measurements."""

from collections import Counter
from dataclasses import replace
from itertools import islice

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import state_probe as probe
from dev_slm_liquid.curriculum import window_state
from dev_slm_liquid.model import scratch


@pytest.fixture(scope="module")
def tok():
    texts = [e.prompt() for e, _ in probe.pairs("train")]
    return DevelopmentalTokenizer.train(texts + ["to red blue green white"] * 100, vocab_size=512, min_frequency=2)


def test_held_out_twins_match_and_have_distinct_correct_buttons():
    domains = []
    for split in ("train", "development"):
        rows = list(probe.pairs(split))
        domains.append({e.device for e, _ in rows})
        assert Counter(e.correct for e, _ in rows) == dict.fromkeys(probe.COLORS, 48)
        for (e, h), (twin, other) in zip(rows[::2], rows[1::2], strict=True):
            assert e.scope == twin.scope and e.prompt() == twin.prompt()
            assert (e.correct, twin.correct) == e.options == twin.options
            assert len(h) == len(other) == 34 and h[2:] == other[2:]
            assert h[:2] == [replace(r, lit=not r.lit) for r in other[:2]]
            assert tuple(h[: len(e.history)]) == e.history
            assert all(r.panel != e.panel for r in e.history[-6:])
    assert domains[0].isdisjoint(domains[1])
    with pytest.raises(ValueError):
        list(probe.pairs("confirmation"))


def test_state_decoder_separates_color_and_ordinal_success():
    train, held = ([e for e, _ in probe.pairs(split)] for split in ("train", "development"))
    labels = torch.tensor([probe.COLORS.index(e.correct) for e in train])
    x = torch.nn.functional.one_hot(labels, 4).float()
    assert probe.decode(x, x, train, held)["color"] == 1
    zeros = x * 0
    result = probe.decode(zeros, zeros, train, held)
    assert result["color"] == 0.25 and result["conditional"] == result["success_position"] == 0.5
    position = torch.arange(len(x)).remainder(2).float()[:, None]
    assert probe.decode(position, position, train, held)["success_position"] == 1


@pytest.mark.parametrize("arm", ["BLC", "BACA"])
@torch.no_grad()
def test_probe_matches_training_features_and_preserves_parameters(monkeypatch, tok, arm):
    m = scratch(arm, gain=0.125)
    m.cell.O.weight.normal_(std=0.02)
    before = _fingerprint(m)
    rows = list(islice(probe.pairs("development"), 4))
    monkeypatch.setattr(probe, "pairs", lambda split: rows)
    examples, states, routing = probe.trajectory_states(m, tok, "development")
    for lag in (0, 9, 32, "return"):
        for i, (e, h) in enumerate(rows):
            part = e if lag == "return" else replace(e, history=tuple(h[: 2 + lag]))
            torch.testing.assert_close(states[lag][i], window_state(m, tok, part), atol=2e-5, rtol=2e-5)
    if arm == "BACA":
        assert routing["original_counts_correct"] == len(rows) and routing["original_unchanged"]
    assert _fingerprint(m) == before and m.frozen_h is None


def test_logits_track_change_even_without_a_flip():
    scores = torch.tensor([[5.0, 2.0, 1.0], [4.0, 3.0, 1.0], [1.0, 4.0, 2.0], [3.0, 1.0, 2.0]])
    options = torch.tensor([[0, 1]] * 4)
    metrics = probe.summarize_logits(scores, scores, options)
    assert metrics["ranked_flips"] == metrics["top1_flips"] == 1
    assert metrics["aligned_pairs"] == 1
    assert metrics["mean_aligned_change"] == -1.5
    assert metrics["mean_abs_change"] == 3.5
    assert metrics["vs_zero_logit_rms"] == 0


@torch.no_grad()
def test_batched_counterfactuals_use_one_state_per_row(tok):
    m = scratch("BACA", gain=0.125)
    m.cell.O.weight.normal_(std=0.02)
    examples = [e for e, _ in islice(probe.pairs("development"), 4)]
    states = torch.randn(4, 32)
    logits = probe.prefill(m, tok, examples, states)
    for i, e in enumerate(examples):
        view = probe.copy(m)
        view.frozen_h = states[i]
        ids = torch.tensor([[*tok.encode(e.prompt()), *tok.reg_ids]])
        expected = view.forward_logits(ids, num_loops=4)[0][0, -1]
        torch.testing.assert_close(logits[i], expected, atol=2e-5, rtol=2e-5)
    assert m.frozen_h is None


@torch.no_grad()
def test_goal_only_cost_matches_unconstrained_prefill(tok):
    examples = [e for e, _ in islice(probe.pairs("development"), 4)]
    # Ensure each scored symbol has a single token even with a small local vocabulary.
    symbols = ["to", *probe.COLORS]
    assert all(len(tok.encode(" " + s)) == 1 for s in symbols)
    m = scratch("BACA", gain=0.125)
    m.cell.O.weight.normal_(std=0.1)
    states = torch.randn(len(examples), 32)
    before = _fingerprint(m)
    costs = probe.goal_cost(m, tok, examples, {"zero": None, "actual": states, "throughout": states})
    logits = probe.prefill(m, tok, examples, states, goal_only=True)
    target = torch.tensor([probe.token(tok, e.correct) for e in examples])
    expected = torch.nn.functional.cross_entropy(logits, target)
    assert costs["actual"]["button_nll"] == pytest.approx(float(expected), abs=1e-5)
    assert costs["zero"]["to_nll"] != costs["actual"]["to_nll"]
    assert costs["zero"]["plain_to_prob"] == costs["actual"]["plain_to_prob"]
    assert costs["throughout"]["plain_to_prob"] != costs["actual"]["plain_to_prob"]
    assert _fingerprint(m) == before


def test_invalid_responses_do_not_count_as_switches(tok, monkeypatch):
    def fake_ask(session, manager, e, reset):
        assert reset and not session.journal
        return {"free": "", "scores": [0.0, 1.0]}

    monkeypatch.setattr(probe, "ask", fake_ask)
    outcome = probe.reversal_swaps(scratch("U"), tok)
    assert outcome["valid_replies"] == outcome["valid_pairs"] == outcome["free_flips"] == 0
    assert outcome["ranked_flips"] == outcome["mean_abs_change"] == 0
