"""Matched Phase 1 continuations and controller diagnostics."""

from collections import Counter
from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import fork_a as phase
from dev_slm_liquid import fork_a_health as health
from dev_slm_liquid.curriculum import trial
from dev_slm_liquid.gates import matched


@pytest.fixture(scope="module")
def tok():
    texts = [trial(1, i).prompt() for i in range(64)]
    return DevelopmentalTokenizer.train(texts + ["to red blue green white"] * 100, vocab_size=512, min_frequency=2)


def test_twins_and_visibility_across_curriculum():
    scenes = Counter()
    for step in range(phase.STEPS):
        rows = phase.lesson(step)
        assert len(rows) == 4
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            scenes[a.scene] += 1
            assert a.options == b.options and a.correct != b.correct
            assert a.scope == b.scope
            for goal in (True, False):
                assert phase.prompt(a, visible=False, goal=goal) == phase.prompt(b, visible=False, goal=goal)
                assert phase.prompt(a, visible=True, goal=goal) != phase.prompt(b, visible=True, goal=goal)
                for e in (a, b):
                    seen = [r for r in e.history if r.panel == e.panel and r.device == e.device][:2]
                    assert len(seen) == 2 and [r.button for r in seen if r.lit] == [e.correct]
                    if e.scene == "renewal":
                        assert all(r.panel != e.panel for r in e.history[-6:])
    assert scenes == dict(visible=240, renewal=40, reversal=20, noise=20)


def test_only_score_causal_continuations(tok):
    for e in phase.lesson(81):
        for visible in (True, False):
            plain, goal = [phase.continuation(tok, e, visible, g) for g in (False, True)]
            stem = phase.prompt(e, visible=visible, goal=True)[0]
            n = len(tok.encode(stem))
            assert torch.equal(plain[0][:n], goal[0][:n])
            assert plain[1][n - 1, 0] != goal[1][n - 1, 0]
            for ids, y in (plain, goal):
                assert (y[: n - 1] == -100).all()
                i = ids.tolist().index(tok.reg_ids[0])
                assert (y[i - 1 : i + 3] == -100).all()
                assert y[i + 3 : -1, 0].tolist() == tok.encode(" " + e.correct + "\n")
                for horizon in range(1, 5):
                    assert (y[i - horizon : i, horizon - 1] == -100).all()
    with pytest.raises(ValueError, match="public train"):
        phase.continuation(tok, trial(1, 0, "development"), True, False)


def test_one_read_broadcast_over_both_syntaxes_and_visibility(tok, monkeypatch):
    model = phase.build("BACA")
    rows = phase.lesson(0)
    seen = []

    def read(m, t, e):
        seen.append(e)
        return torch.full((32,), float(len(seen)))

    def compute(view, x, y, *args, **kwargs):
        state = view.frozen_h
        assert state.shape == (16, 1, 32)
        assert state[:, 0, 0].tolist() == [i for i in range(1, 5) for _ in range(4)]
        return x.sum(), {}

    monkeypatch.setattr(phase, "window_state", read)
    monkeypatch.setattr(type(model), "compute_loss", compute)
    phase.batch_loss(model, tok, rows)
    assert seen == rows and model.frozen_h is None


def test_regime_is_counterbalanced_and_separate_from_action():
    domains = []
    for split in ("train", "development"):
        rows = list(health.regimes(split))
        domains.append({e.device for e, *_ in rows})
        assert len(rows) == 192
        assert len(Counter((p, other, y, len(e.history)) for e, p, other, y in rows)) == 48
        for i in range(0, len(rows), 4):
            for j in (i, i + 1):
                (a, p, other, y), (b, q, second, z) = rows[j], rows[j + 2]
                assert (p, other) == (q, second) and p != other and y != z
                assert a.history[-2:] == b.history[-2:] and a.correct == b.correct
                assert a.history[-3].lit == bool(y)
    assert domains[0].isdisjoint(domains[1])
    with pytest.raises(ValueError):
        list(health.regimes("confirmation"))


def test_count_only_valid_flips_and_report_direction(tok, monkeypatch):
    e = trial(1, 0, "development")
    other = next(c for c in e.options if c != e.correct)
    twin = replace(e, correct=other)
    a, b = (health.probe.token(tok, c) for c in (e.correct, other))
    nl = tok.token_to_id("\n")
    choices = torch.tensor([[a, nl], [b, nl], [b, nl], [a, nl], [a, nl], [b, b]])
    monkeypatch.setattr(health, "greedy", lambda *args: choices)
    result = health.action_test(None, tok, [e, twin] * 3, None, False, True)
    assert result["valid"] == 5 and result["correct"] == 3
    assert result["flips"] == 2 and result["both_correct"] == 1


@pytest.mark.gpu
def test_no_architecture_changes_and_matched_gradients(tok):
    results = {}
    for name in phase.DESIGNS:
        model = phase.build(name).cuda()
        before = _fingerprint(model)
        assert model.counts()["inference_total"] < 2_000_000
        model.train()
        loss, n, k = phase.batch_loss(model, tok, phase.lesson(81))
        loss.backward()
        if model.cell:
            assert model.cell.O.weight.grad.norm() > 0 and model.frozen_h is None
        assert _fingerprint(model) == before
        results[name] = dict(stream="same", positions=n, ntp_targets=k)
    matched(results)


@torch.no_grad()
def test_greedy_scores_the_emitted_token_and_uses_no_options(tok):
    model = phase.build("BLC")
    model.cell.O.weight.normal_(std=0.03)
    texts = [phase.prompt(e, visible=bool(i), goal=True)[1] for i, e in enumerate(phase.lesson(0)[:2])]
    states = torch.randn(2, 32)
    generated = health.greedy(model, tok, texts, states)
    for text, state, output in zip(texts, states, generated, strict=True):
        view = health.copy(model)
        view.frozen_h = state
        ids = [*tok.encode(text), *tok.reg_ids]
        for token in output.tolist():
            logits = view.forward_logits(torch.tensor([ids]), num_loops=4)[0]
            assert token == int(logits[0, -1].argmax())
            ids.append(token)
    assert model.frozen_h is None


def test_wrong_snapshot_or_variant_is_rejected(tmp_path):
    directory = tmp_path / "BACA"
    directory.mkdir()
    model = phase.build("BACA")
    state = dict(
        name="BACA",
        design=phase.asdict(model.design),
        metrics={"step": 0},
        weights=model.state_dict(),
        calibration=None,
        fingerprint=_fingerprint(model),
    )
    path = directory / "0.pt"
    torch.save(state, path)
    loaded, _ = phase.load(tmp_path, "BACA", 0)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    for key, value in (("name", "mean"), ("design", {}), ("fingerprint", "bad"), ("metrics", {"step": 1})):
        torch.save({**state, key: value}, path)
        with pytest.raises(ValueError, match="snapshot"):
            phase.load(tmp_path, "BACA", 0)
