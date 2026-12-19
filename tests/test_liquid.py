"""CPU contracts and a separate real GPU backward pass for the opt-in Unified branches."""

from dataclasses import replace
from math import log

import pytest
import torch

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import MemoryManager, Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.contexts import CODES, Bank, Event, Evidence, History
from dev_slm_liquid.experiment import classify, paired_interval
from dev_slm_liquid.liquid import EXTRA, Calibration, Liquid, Trace, regulate
from dev_slm_liquid.mesu import MESU, Envelope, proposal
from dev_slm_liquid.model import BASE_HASH, pristine_reference, scratch
from dev_slm_liquid.scan import Row
from dev_slm_liquid.session import Record, Session
from dev_slm_liquid.spectral import audit
from dev_slm_liquid.stream import Reading, batch, trajectory

SCOPE = Scope("test", "train")
IDS = torch.tensor([[32, 33, 35, 40, 52, 66, 74, 89, 95]])
ROWS = (Row(SCOPE, (Event("abc", 0, 3, 2), Event("def", 4, 7, 5))),)


@pytest.fixture
def tok():
    return DevelopmentalTokenizer.train(
        ["Striped panel. At the lamp, I press red. The indicator is on."] * 20, vocab_size=512, min_frequency=2
    )


def test_independent_backbone_reference_and_rng():
    before = torch.get_rng_state()
    assert pristine_reference(1701) == BASE_HASH
    other = pristine_reference(1702)
    assert other != BASE_HASH and scratch("BACA", seed=1702).base_hash == other
    assert torch.equal(before, torch.get_rng_state())
    assert _fingerprint(scratch("U")) == BASE_HASH


def test_free_response_diagnostics():
    options = ["red", "blue"]
    assert classify(" Red.", options, "red") == "correct"
    assert classify("blue", options, "red") == "wrong_choice"
    for reply in ("", "red or blue", "I press red", "green"):
        assert classify(reply, options, "red") == "invalid"


def test_pristine_variants_and_partitions(tmp_path, monkeypatch):
    for arm, extra in EXTRA.items():
        model = scratch(arm)
        assert model.base_hash == BASE_HASH
        assert model.counts()["inference_total"] == 1968936 + extra
        grouped = [id(p) for group in model.parameter_groups_for_optim() for p in group]
        assert len(grouped) == len(set(grouped)) == len(list(model.parameters()))
        if model.cell:
            _, decay, no_decay = model.parameter_groups_for_optim()
            for p in model.cell.parameters():
                assert any(p is q for q in (decay if p.ndim == 2 else no_decay))
        torch.testing.assert_close(
            model.forward_hidden(IDS, num_loops=2, rows=ROWS)[0],
            model.forward_hidden(IDS, num_loops=2)[0],
            rtol=0,
            atol=0,
        )
    tok = tmp_path / "tokenizer"
    tok.write_bytes(b"synthetic")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    path = tmp_path / "initial.pt"
    meta = runtime.initialize(path, tok)
    assert meta["steps"] == meta["positions"] == 0
    assert meta["state_sha256"] == _fingerprint(runtime.load_initial(path, "BACA"))
    with pytest.raises(FileExistsError):
        runtime.initialize(path, tok)
    with pytest.raises(ValueError):
        runtime.load_initial(path, "BLC")
    data = torch.load(path, weights_only=True)
    data["weights"]["cell.O.weight"].add_(1)
    torch.save(data, path)
    with pytest.raises(ValueError):
        runtime.load_initial(path, "BACA")


def test_orthogonal_control_keeps_training_heads_and_budget():
    model = scratch(gain=0.125, rotate=True)
    ref = scratch(gain=0.125)
    assert model.cfg.tier.endswith("-ROT") and model.counts() == ref.counts()
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), rtol=0, atol=0)
    h = torch.randn(1, 7, 256)
    left, right = h.chunk(2, -1)
    rotated = torch.cat([-right, left], -1)
    torch.testing.assert_close(model.embedder.project_logits(h), ref.embedder.project_logits(rotated))
    for head in model.mtp_heads:
        torch.testing.assert_close(
            model.embedder.project_logits(h, head.weight), ref.embedder.project_logits(h, head.weight)
        )


def test_cell_time_gate_and_gradients():
    cell = Liquid()
    x, h = torch.randn(5, 256), torch.rand(5, 32)
    codes = CODES[:5]
    torch.testing.assert_close(CODES @ CODES.T, torch.eye(8))
    first = cell(x, h, code=codes)
    assert torch.equal(first.h, cell(x, h).h)
    assert torch.equal(h, cell(x, h, dt=0).h)
    for dt in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            cell(x, h, dt=dt)
    cell.residual(first.h).sum().backward()
    for name, p in cell.named_parameters():
        assert bool(p.grad.abs().sum()) == (name == "O.weight")
    cell.zero_grad()
    with torch.no_grad():
        cell.O.weight.normal_(std=0.001)
        cell.G.weight.normal_(std=0.1)
    step = cell(x, h, code=codes)
    assert not torch.equal(step.h, cell(x, h).h)
    assert step.h.abs().max() <= 1 and (step.rate <= 2 * cell.nominal).all()
    cell.residual(step.h).square().sum().backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in cell.parameters())
    with torch.no_grad():
        cell.L.weight.zero_()
    step = cell(torch.zeros_like(x), torch.zeros_like(h))
    torch.testing.assert_close(torch.exp(-step.rate * log(2) / cell.nominal), torch.full_like(h, 0.5))


def test_traces_and_frozen_outcome_history():
    v = torch.tensor([1.0, 2.0])
    trace = Trace(torch.full_like(v, 0.8), torch.full_like(v, 0.5))
    thresholds = Calibration(*(torch.full_like(v, t) for t in (0.4, 1.5, 2.5)))
    torch.testing.assert_close(regulate(v, trace, True, thresholds)[0], torch.tensor([0.8, 0.64]))
    assert regulate(v, trace, False, thresholds)[0].eq(1).all()
    assert regulate(v * 2, trace, True, thresholds)[0].eq(1).all()
    assert -log(History(100, 0).probability(False)) == pytest.approx(4.625, abs=0.001)
    assert -log(History(60, 40).probability(False)) == pytest.approx(0.91, abs=0.01)


@torch.no_grad()
def test_rollback_split_and_renewal():
    bank, cell = Bank(SCOPE), Liquid()

    def observe(outcome, panel=0):
        event = Event(str(bank.cursor), 0, 1, 1, "lamp", "red", "light", outcome)
        item = Evidence(event, torch.randn(256), (panel,), CODES[panel])
        bank.observe(cell, item)
        return item

    for _ in range(16):
        observe(True)
    old = bank.active
    frozen = bank.current
    bad = observe(False)
    assert bank.probe and bank.current is frozen
    assert not torch.equal(bank.tentative, frozen.h)
    with pytest.raises(ValueError):
        bank.observe(cell, bad)
    observe(True)
    observe(True)
    assert bank.decisions[-1][1] == "false_alarm" and bank.tentative is None
    assert bank.current.counts[bad.event.key] == History(18, 1)
    prior = bank.current
    for _ in range(3):
        observe(False, 1)
    assert bank.active != old and bank.slots[old] is prior
    assert bank.current.counts[bad.event.key] == History(0, 3)
    assert bank.match(CODES[0]) == (old, False)
    observe(True)
    assert bank.active == old and bank.decisions[-1][1] == "restore"
    assert bank.current.counts[bad.event.key] == History(19, 1)


@torch.no_grad()
@pytest.mark.parametrize("arm", ["BLC", "BACA"])
def test_incremental_prefill_future_isolation_and_depth(arm):
    model = scratch(arm)
    model.cell.O.weight.normal_(std=0.1)

    def forward(ids=IDS, depth=4, rows=ROWS, **kw):
        return model.forward_hidden(ids, num_loops=depth, use_cache=True, rows=rows, **kw)[:2]

    full, cache = forward()
    for r in (8, 12):
        _, deeper = forward(depth=r)
        assert deeper.cursors[0].bank.cursor == 2
        torch.testing.assert_close(cache.cursors[0].h, deeper.cursors[0].h)
    for cut in range(1, IDS.size(1)):
        head, past = forward(IDS[:, :cut])
        tail, present = forward(IDS[:, cut:], rows=(), past_cache=past)
        torch.testing.assert_close(full, torch.cat([head, tail], 1), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(present.cursors[0].h, cache.cursors[0].h, atol=1e-5, rtol=1e-5)
    changed = IDS.clone()
    changed[:, 6:] += 100
    torch.testing.assert_close(full[:, :6], forward(changed)[0][:, :6])
    assert cache.expand_batch(3).cursors[2].bank.cursor == 2


def test_prefix_controls_skip_and_checkpoint_equivalence():
    m = scratch().train()
    ids = torch.tensor([[20, 21, 22, 23, 3, 4, 5, 6, 33, 34, 35, 36]])
    plan = (
        Row(
            SCOPE,
            (Event("a", 0, 1), Event("b", 1, 3), Event("cross", 3, 5), Event("regs", 5, 8), Event("c", 8, 10, 9)),
            4,
        ),
    )
    mask = torch.from_numpy(build_prefix_lm_allow_mask(ids.size(1), 4))
    with torch.no_grad():
        m.cell.O.weight.normal_(std=0.02)
        cache = m.forward_hidden(ids, num_loops=4, rows=plan, attention_allow_mask=mask, use_cache=True)[1]
        assert cache.cursors[0].bank.cursor == 2

    def gradients(checkpoint):
        m.zero_grad()
        loss, _ = m.compute_loss(
            ids,
            ids.roll(-1, 1),
            num_loops=4,
            prefix_len=4,
            attention_allow_mask=mask,
            rows=plan,
            checkpoint_loops=checkpoint,
            deep_supervision=True,
        )
        loss.backward()
        return {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    torch.testing.assert_close(gradients(True), gradients(False), rtol=1e-4, atol=1e-5)


def test_span_boundary_matches_two_independent_sums():
    m = scratch()
    store = TokenIdEpisodicStore(max_episodes=4, key_dim=128)
    record = store.add_episode("one", [40, 41, 42, 43])
    memory = m.encode_episodic_memory(pack_chunk_episodes(store, [[[record]]], k_mem=4))
    labels = torch.tensor([[40, 41, 42, 43]])
    hidden = torch.randn(1, 4, 256)
    pointer = m._view(labels, (Row(SCOPE, (Event("one", 0, 3),)),)).pointer
    score = pointer.log_likelihood(hidden, labels, memory, m.embedder)
    parts = [m.pointer.log_likelihood(hidden[:, i : i + 2], labels[:, i : i + 2], memory, m.embedder) for i in (0, 2)]
    torch.testing.assert_close(score, sum(parts))


def test_register_mapping_and_partition_rejection(tok):
    from dev_slm_liquid.stream import plan

    row, _ = trajectory(tok, 5, "prefix_lm")
    spans = (Event("first", 0, 30), Event("straddles", 90, 102), Event("after", 102, 120, 105))
    mapped = plan(row, spans)
    assert mapped.events == (spans[0], Event("after", 106, 124, 109))
    with pytest.raises(ValueError):
        plan(row, (Event("bad", 0, len(row.ids) + 1),))
    with pytest.raises(ValueError):
        Row(SCOPE, (Event("one", 0, 1), Event("one", 2, 3)))
    m = scratch()
    for foreign in (
        Scope("other", "development"),
        replace(SCOPE, session="private"),
        replace(SCOPE, grants=("secret",)),
    ):
        with pytest.raises(ValueError):
            m.compute_loss(IDS, IDS, rows=(replace(ROWS[0], scope=foreign),))


def test_session_idempotence_revocation_and_no_writes(tok):
    m = scratch()
    scope = Scope("room", session="owner")
    s = Session(m, tok, scope)
    r = Record(scope, "first", "controller", 1, Reading("Striped", "lamp", "red", True))
    s.observe(r)
    before = s.bank
    with pytest.raises(ValueError):
        s.observe(r)
    with pytest.raises(ValueError):
        s.observe(replace(r, scope=replace(scope, edition=2)))
    with MemoryManager(tok) as manager:
        s.answer(scope, manager, "Striped panel. I press", cue="Striped", options=("red", "blue"), max_ids=2)
    assert s.bank is before and len(s.journal) == 1 and m.core._merged_entry_weights is None
    s.observe(replace(r, uid="replacement", revision=2))
    assert len(s.journal) == 1 and s.bank.cursor == 1
    with pytest.raises(ValueError):
        s.observe(replace(r, uid="stale"))
    s.revoke(scope, r.source)
    assert not s.bank.slots
    with pytest.raises(ValueError):
        s.observe(replace(r, uid="revive", revision=3))


def assert_same_posterior(left, right):
    for key in ("tier", "origin", "seen", "records", "envelope", "guarded", "history", "updates"):
        assert left.pop(key) == right.pop(key)
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_mesu_restart_rollback_and_audit():
    m = scratch()
    small = torch.tensor(0.05)
    zero = torch.tensor(0.0)
    assert proposal(zero, small, zero, 2 * small, zero, zero, 128)[1].item() == pytest.approx(0.050146484)
    assert proposal(zero, small, zero, 2 * small, zero, zero, float("inf"))[1] == small
    opt = MESU(m)
    with pytest.raises(RuntimeError):
        opt.model.parameter_groups_for_optim()
    before = opt.state_dict()
    with pytest.raises(FloatingPointError):
        opt.step("one", lambda model: model.cell.O.weight.sum() * torch.nan)
    assert_same_posterior(before, opt.state_dict())

    def objective(model):
        return sum(p.square().sum() for p in model.cell.parameters())

    opt.step("one", objective)
    recovered = MESU(m)
    recovered.load_state_dict(opt.state_dict())
    assert recovered.step("two", objective) == opt.step("two", objective)
    assert_same_posterior(recovered.state_dict(), opt.state_dict())
    assert _fingerprint(m) == opt.origin
    rng = torch.Generator().manual_seed(1701)
    x, h = torch.randn(256, generator=rng), torch.randn(32, generator=rng)
    code = CODES[0]
    step = m.cell(x, h, code=code)
    for head in ("rate", "candidate"):
        report, edit = audit(
            m.cell, step, code, head, 1, posterior={k: v / 2 for k, v in opt.scale.items()}, prior=opt.scale
        )
        assert report["relative_error"] < 1e-4 and report["protection"] == pytest.approx(log(4))
        edited = m.cell(x, h, code=code, intervention=edit)
        assert torch.equal(edited.h[2:], step.h[2:])
    env = Envelope()
    env.history = [1.0] * 100
    assert env.factor(4) == 0.5
    assert paired_interval([[[1, 1], [1, 1]]])["ci"] == [1, 1]


def test_frozen_materialization(tok):
    from dev_slm.data.development_stream import Observation
    from dev_slm.data.worlds import Book
    from dev_slm.train.development import initial, plan_update
    from dev_slm_liquid.stream import matched_update

    class Synthetic:
        def observe(self, w, tok):
            scope = Scope(str(w["world"]), "train")
            return Observation(Book(scope, ()), tuple(range(40, 240)), w["source"], w["layout"], w["memory"])

    ticket = plan_update(initial())
    deliveries = matched_update(ticket, tok, Synthetic())
    assert sum(d.prepared.stats["physical"] for d in deliveries) == 32768
    assert sum(r.prefix == 96 for d in deliveries for r in d.rows) == 8
    for row, w in zip((r for d in deliveries for r in d.rows), ticket["windows"], strict=True):
        assert bool(row.events) == (w["source"] in ("actions", "conventions") and not w["memory"])
    with pytest.raises(ValueError):
        matched_update(dict(ticket, positions=0), tok, Synthetic())


def test_joint_recovery_and_matched_delivery(tmp_path, tok):
    delivery = batch(tok, [trajectory(tok, 4)])
    assert delivery.fingerprint == batch(tok, [trajectory(tok, 4)]).fingerprint
    joint = runtime.Joint(scratch("BLC", gain=0.125))
    joint.update([delivery], 2)
    path = tmp_path / "resume.pt"
    joint.save(path)
    other = runtime.Joint.restore(path, arm="BLC", stream=joint.stream)
    assert other.update([delivery], 2) == joint.update([delivery], 2)
    assert _fingerprint(joint.model) == _fingerprint(other.model)


@pytest.mark.gpu
def test_cuda_liquid_backward(tok):
    m = scratch(gain=0.125).cuda()
    joint = runtime.Joint(m)
    delivery = batch(tok, [trajectory(tok, 4, "prefix_lm")])
    stats = joint.update([delivery], 4)
    assert stats["events"] > 0 and stats["branch_norm"] > 0
    assert joint.update([delivery], 4)["branch_norm"] > 0
    assert all(p.grad.isfinite().all() for p in m.cell.parameters())
    serving = _fingerprint(m)
    successor = MESU(m)
    assert successor.learn(delivery, 4)["draws"] == 2
    with pytest.raises(ValueError, match="duplicate observation"):
        successor.learn(replace(delivery, fingerprint="regrouped"), 4)
    assert serving == _fingerprint(m)
