"""Leakage, state isolation and inference parity controls for the protected bank."""

from copy import copy
from dataclasses import replace

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import MemoryManager, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.binding import V414
from dev_slm_liquid.buttons_v41 import question
from dev_slm_liquid.contexts import Bank, Event, Evidence, Probe, visible_subject
from dev_slm_liquid.curriculum import window_state
from dev_slm_liquid.model import scratch
from dev_slm_liquid.scan import cue_key
from dev_slm_liquid.score_v414 import protected, validate
from dev_slm_liquid.session import Record, Session
from dev_slm_liquid.stream import Reading
from dev_slm_liquid.study_v412 import button_step, buttons, fresh, probe_rows
from dev_slm_liquid.supplied import target

SCOPE = Scope("synthetic", "development", session="owner")
CUE = (101, 102)


@pytest.fixture(scope="module")
def tok():
    lines = []
    for i in range(8):
        for e in buttons(i, False) + probe_rows("mixed16", i, "buttons"):
            lines.extend(r.text() for r in e.history)
            lines.append(question(e, True) + " " + e.correct + "\n")
    return DevelopmentalTokenizer.train(lines * 8, vocab_size=1024, min_frequency=2)


def item(uid, noun, *, cue=CUE, dt=1.0):
    e = Event(str(uid), 0, 8, 2, noun, "red", "indicator", True, dt=dt, subject=(2, 3), action_span=(5, 6))
    return Evidence(e, torch.ones(256) * (uid + 1), cue, None, torch.ones(16))


def test_budget_and_runtime(tmp_path, monkeypatch):
    a = fresh("v413", 1701)
    b = protected(a)
    assert _fingerprint(a) == _fingerprint(b)
    assert isinstance(b.design, V414)
    assert b.counts()["inference_total"] == sum(p.numel() for p in b.parameters()) == 2004481
    for capacity in (True, 0, 17):
        with pytest.raises(ValueError):
            V414(subject_capacity=capacity)
    tokenizer = tmp_path / "tokenizer"
    tokenizer.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tokenizer))
    path = tmp_path / "init.pt"
    meta = runtime.initialize(path, tokenizer, design=V414())
    assert meta["schema"] == "unified-liquid-v4.1.4"
    assert runtime.load_initial(path, "BACA").design == V414()


@torch.inference_mode()
def test_collision_protection_and_fork_eviction():
    m = scratch(design=V414(subject_capacity=2))
    bank = Bank(SCOPE)
    bank.observe(m.cell, item(0, "box"))
    old = bank.current.h.clone()
    fork = bank.fork()
    fork.observe(m.cell, item(1, "box-car"))
    assert not torch.equal(old, fork.current.h)
    assert torch.equal(old, fork.read_prompt(None, CUE, "a box,")[1])
    assert not torch.equal(old, fork.read_prompt(None, CUE, "a box-car,")[1])
    assert len(bank.current.subjects) == 1 and torch.equal(bank.current.h, old)
    for text in ("box and box-car", "boxcar", ""):
        assert fork.read_prompt(None, CUE, text)[1] is fork.current.h
    assert fork.read_prompt(None, (300,), "box")[1] is fork.current.h
    fork.observe(m.cell, item(2, "box"))
    assert not torch.equal(old, fork.read_prompt(None, CUE, "box")[1])
    fork.observe(m.cell, item(3, "cup"))
    assert set(fork.current.subjects) == {(CUE, "box"), (CUE, "cup")}
    fork.observe(m.cell, item(4, "chair", dt=0))
    assert (CUE, "chair") not in fork.current.subjects
    assert visible_subject("box-car", ("box",)) is None


@torch.inference_mode()
def test_ambiguity_and_unsettled_state():
    cell = fresh("v414", 1701).cell
    bank = Bank(SCOPE)
    bank.observe(cell, item(0, "lamp"))
    a = bank.active
    bank._open(torch.zeros(256), matrix=True)
    bank.observe(cell, item(1, "lamp", cue=(103,)))
    assert bank.read_prompt(None, CUE, "lamp")[0] == a
    bank.observe(cell, item(2, "lamp"))
    assert bank.read_prompt(None, CUE, "lamp")[1] is bank.current.h
    bank.probe = Probe(("lamp",), (), 0)
    bank.tentative = torch.randn_like(bank.current.h)
    assert bank.read_prompt(None, (103,), "lamp")[1] is bank.tentative


@torch.inference_mode()
def test_session_read_and_revocation(tok):
    m = fresh("v414", 1701)
    session = Session(m, tok, SCOPE, fork_b=False)
    lamp = Reading("Striped", "lamp", "red", True)
    session.observe(Record(SCOPE, "first", "source1", 1, lamp))
    before = session.bank.current.h.clone()
    session.observe_text(SCOPE, "second", replace(lamp, device="kite").text(), source="source2")
    cue = tuple(tok.encode("Striped"))
    key = cue_key(m, cue)
    prompt = "Striped panel. At the lamp, I press"
    assert torch.equal(session.bank.read_prompt(key, cue, prompt)[1], before)
    old = session.bank
    with MemoryManager(tok) as manager:
        session.answer(SCOPE, manager, prompt, max_ids=2)
    assert session.bank is old and session.bank.cursor == 2 and m.frozen_h is None
    session.revoke(SCOPE, "source1")
    assert (cue, "lamp") not in session.bank.current.subjects
    assert (cue, "kite") in session.bank.current.subjects
    assert (cue, "lamp") in old.current.subjects


@pytest.mark.parametrize("arm", ["v414", "mixed414"])
@torch.no_grad()
def test_training_matches_scoped_read(tok, arm):
    model = fresh(arm, 1701)
    rows = buttons(3, False) if arm == "v414" else probe_rows("mixed16", 3, "buttons")
    loss, _, prompt, observed = button_step(model, tok, rows, True, False)
    states = torch.stack([window_state(model, tok, row) for row in rows])
    view = copy(model)
    view.frozen_h = states[:, None]
    x, y = [], []
    for row in rows:
        q = [*tok.encode(question(row, True)), *tok.reg_ids]
        word, stop = target(tok, row.correct)
        x.append(torch.tensor([*q, word]))
        y.append(torch.tensor([-100] * (len(q) - 1) + [word, stop]))
    expected, _ = view.compute_loss(
        pad_sequence(x, batch_first=True, padding_value=tok.pad_id),
        pad_sequence(y, batch_first=True, padding_value=-100),
        num_loops=4,
        checkpoint_loops=False,
    )
    torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
    assert prompt == sum(map(len, x))
    assert observed == sum(len(tok.encode(r.text())) for e in rows for r in e.history)


def test_reference_and_stream_pins():
    stats = dict(
        arm="v413",
        seed=1,
        parameters=2004481,
        fingerprint="trained",
        stream="old",
        steps=400,
        loops=4,
        size=8,
        counts=[5],
        tokenizer="pinned",
    )
    archive = dict(streams={"v413": "old"}, runs={"1_v413": {"fingerprint": "trained"}}, schedule=stats)
    validate(stats, "protected413", 1, archive)
    for edit in (dict(arm="mixed413"), dict(seed=2), dict(fingerprint="new"), dict(stream="other"), dict(steps=401)):
        with pytest.raises(ValueError):
            validate(stats | edit, "protected413", 1, archive)


def test_joint_metrics_must_be_consistent():
    from dev_slm_liquid.report_v414 import check_memory

    keys = "immediate retention varied latest revised neighbor shared return_a stay_b".split()
    row = dict(
        n=120,
        identical=240,
        routed=240,
        both=dict.fromkeys(keys, 120),
        old_and_new=120,
        revise_and_keep=120,
        both_panels=120,
    )
    check_memory(row)
    for edit in (dict(n=119), dict(identical=241), dict(old_and_new=119), dict(both={})):
        with pytest.raises(ValueError):
            check_memory(row | edit)


@pytest.mark.gpu
def test_cuda_protected_gradients(tok):
    model = fresh("mixed414", 1701).cuda().train()
    loss, *_ = button_step(model, tok, probe_rows("mixed16", 2, "buttons"), True, False)
    loss.backward()
    assert loss.isfinite()
    for p in (model.cell.W_k.weight, model.cell.H.weight, model.cell.O_rel.weight):
        assert p.grad is not None and p.grad.isfinite().all()
    assert model.cell.O_rel.weight.grad.norm() > 0
