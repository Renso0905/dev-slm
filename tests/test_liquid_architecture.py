"""Architectural regression checks on short synthetic observations."""

from dataclasses import replace

import pytest
import torch

from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm.model.cooperation import ReadState
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid import runtime
from dev_slm_liquid.architecture import Architecture, bound_heads
from dev_slm_liquid.contexts import CODES, Bank, Event, History
from dev_slm_liquid.liquid import Calibration, Liquid, Trace
from dev_slm_liquid.mesu import MESU
from dev_slm_liquid.model import scratch
from dev_slm_liquid.scan import Cursor, Row, cue_key, pool, scan
from dev_slm_liquid.session import Session
from dev_slm_liquid.spectral import audit
from dev_slm_liquid.stream import batch, trajectory

SCOPE = Scope("world", "train")


def test_habituation_controls_motion_preserves_target_and_spectrum():
    m = scratch()
    cell = m.cell
    x, h = torch.randn(256), torch.rand(32)
    t = torch.ones_like(h)
    conditions = dict(code=CODES[2], trace=Trace(t, t), calibration=Calibration(t * 1e-9, t * 1e-8, t * 1e5))
    baseline = cell(x, h, qualified=False, **conditions)
    quiet = cell(x, h, qualified=True, **conditions)
    assert quiet.gain.min() < 1
    assert torch.equal(baseline.candidate, quiet.candidate)
    assert torch.equal(baseline.rate, quiet.rate)
    assert (quiet.write <= baseline.write).all() and (quiet.write < baseline.write).any()
    assert (quiet.h - h).norm() < (baseline.h - h).norm()
    assert torch.equal(cell(x, h, dt=0, qualified=True, **conditions).h, h)
    channel = int(quiet.candidate.abs().argmax())
    report, _ = audit(cell, quiet, CODES[2], "candidate", channel)
    assert report["score"] == pytest.approx(float(quiet.candidate[channel].detach()), abs=1e-5)
    legacy = Liquid(design=None)
    legacy.load_state_dict(cell.state_dict())
    old = legacy(x, h, qualified=True, **conditions)
    torch.testing.assert_close(old.candidate, legacy.H(old.gain * old.product))
    assert torch.equal(old.write, baseline.write)


def test_exit_gate_is_bounded_on_all_loops_and_memory_queries_preserve_length():
    model = scratch()
    ids = torch.tensor([[35, 44, 52, 63, 70]])
    query = torch.randn(2, 4, 3, 64)
    state = ReadState(torch.randn(2, 3, 32))
    with torch.no_grad():
        model.core.read_update.out.weight.fill_(0.4)
        steered = model.core.read_update.steer(query, state)
        assert not torch.equal(steered, query)
        torch.testing.assert_close(query.norm(dim=-1), steered.norm(dim=-1))
        assert model.core.read_update.steer(query, ReadState()) is query
        model.exit_gate[:, ::2] = -1
        model.exit_gate[:, 1::2] = 3
        store = TokenIdEpisodicStore(max_episodes=2, key_dim=128)
        episode = store.add_episode("visible", [35, 44, 52])
        memory = model.encode_episodic_memory(pack_chunk_episodes(store, [[[episode]]], k_mem=4))

        def run():
            return model.forward_hidden(ids, encoded_mem=memory, num_loops=12)[0]

        raw = run()
        model.exit_gate.clamp_(0, 1)
        torch.testing.assert_close(raw, run(), rtol=0, atol=0)
    heads = torch.tensor([[0.25, 0.25, 3.0, 4.0]])
    bounded = bound_heads(heads, 2, 1.0)
    assert torch.equal(bounded[:, :2], heads[:, :2])
    torch.testing.assert_close(bounded[:, 2:].square().mean(), torch.tensor(1.0))


def test_early_read_before_feedback_and_incremental_parity():
    model = scratch()
    bank = Bank(SCOPE)
    key = cue_key(model, [51])
    bank._open(torch.zeros(256))
    previous = bank.active
    bank.slots[previous] = replace(bank.current, prototype=key.detach(), h=torch.ones(32))
    bank._open(torch.zeros(256))
    bank.slots[bank.active] = replace(bank.current, prototype=-key.detach())
    active = bank.active
    event = Event("return", 0, 4, 1, "lamp", "red", "light", True)
    ids = torch.tensor([[51, 52, 53, 54]])
    raw = model.forward_prelude_hidden(ids)
    cursor = Cursor(Row(SCOPE, (event,)), bank, bank.current.h)
    with torch.no_grad():
        model.cell.O.weight.normal_(std=0.01)
    head, (cut,) = scan(model, raw[:, :2], ids[:, :2], [cursor])
    assert cut.bank.cursor == 0 and cut.bank.active == active
    assert cut.h.mean() > 0.99 and not bank.current.h.any()
    tail, (end,) = scan(model, raw[:, 2:], ids[:, 2:], [cut])
    full, (complete,) = scan(model, raw, ids, [cursor])
    assert end.bank.active == complete.bank.active == previous and end.bank.cursor == 1
    torch.testing.assert_close(full, torch.cat([head, tail], dim=1))
    other = replace(cursor, row=Row(SCOPE, (replace(event, outcome=False),)))
    alt, _ = scan(model, raw, ids, [other])
    torch.testing.assert_close(full[:, :3], alt[:, :3])


def test_cue_learning_and_selective_copy_on_split():
    model = scratch(design=Architecture(split_carry=0.5))
    cell = model.cell
    k = cue_key(model, [44, 45])
    k.retain_grad()
    values = torch.randn(6, 256, requires_grad=True)
    pool(cell, values, k).square().sum().backward()
    assert k.grad.norm() > 0 and cell.P.weight.grad.norm() > 0
    assert model.embedder.emb.weight.grad.norm() > 0
    bank = Bank(SCOPE)
    x = torch.randn(256)
    bank._open(x)
    parent = bank.active
    e = Event("a", 0, 1, 1, "valve", "green", "light", True)
    bank.slots[parent] = replace(bank.current, h=torch.ones(32), prototype=CODES[0], counts={e.key: History(9, 0)})
    bank._open(x, cell.design.split_carry)
    assert bank.current.h.eq(0.5).all() and not bank.current.counts and not bank.current.sources
    assert not bank.current.trace.a.any() and not bank.current.trace.d.any()
    assert bank.slots[parent].counts[e.key].n == 9
    bank.slots[bank.active] = replace(bank.current, prototype=CODES[1])
    query = (0.85 * CODES[0] + 0.35 * CODES[1]).requires_grad_()
    selected, read = bank.read(query, soft=True)
    assert selected == parent and 0.5 < float(read.mean().detach()) < 1
    assert torch.autograd.grad(read.sum(), query)[0].norm() > 0
    with pytest.raises(ValueError):
        Architecture(split_carry=1.1)


def test_text_only_observations_and_multivalued_evidence():
    tok = DevelopmentalTokenizer.train(
        ["Striped panel. At the lamp, I press red\nThe indicator is amber\n"] * 20, vocab_size=512, min_frequency=2
    )
    scope = Scope("room", session="observer")
    s = Session(scratch(), tok, scope)
    prefix = "Striped panel. At the lamp, I press red\nThe indicator is "
    categories = ("amber", "green", "blue")
    for i in range(16):
        s.observe_text(scope, str(i), prefix + "amber\n", categories=categories)
    counts = next(iter(s.bank.current.counts.values()))
    assert counts.n == 16 and counts.probability("blue") == pytest.approx(1 / 19)
    s.observe_text(scope, "unknown", prefix + "missing", categories=categories)
    s.observe_text(scope, "prose", "A cold morning.")
    assert next(iter(s.bank.current.counts.values())).n == 16
    for j in range(3):
        s.observe_text(scope, "change" + str(j), prefix + "green", categories=categories)
    assert len(s.bank.slots) == 2
    assert next(iter(s.bank.current.counts.values())).counts == (0, 3, 0)
    s.revoke(scope, "observations")
    assert not s.bank.slots


def test_optional_depth_anchor_lora_and_versioned_restart(tmp_path, monkeypatch):
    settings = Architecture(shared_depth=True, condition_anchor=True, split_lora=True)
    tok = tmp_path / "tok"
    tok.write_bytes(b"fixture")
    monkeypatch.setattr(runtime, "TOKENIZER", runtime.sha(tok))
    for i, design in enumerate((None, settings)):
        path = tmp_path / f"{i}.pt"
        meta = runtime.initialize(path, tok, design=design)
        m = runtime.load_initial(path, "BACA")
        assert m.design == design
        assert meta["schema"] == f"unified-liquid-v{i + 1}"
        assert m.counts()["inference_total"] == 1_992_584
    x = torch.randn(1, 3, 256)
    with torch.no_grad():
        for b in m.core.lora_b.values():
            b.normal_(std=0.1)
        m.cell.O.weight.normal_(std=0.01)

    def project(entry):
        return m.core._apply_linear(x, "wq", use_entry_lora=entry, ctx_gate=torch.ones(1, 3, 8))

    prior = project(True)
    b = m.core.lora_b["wq"]
    assert torch.autograd.grad(prior.sum(), b)[0][:, 4:].eq(0).all()
    assert torch.autograd.grad(project(False).sum(), b)[0][:, :4].eq(0).all()
    m.core.merge_entry_lora_for_inference()
    torch.testing.assert_close(prior, project(True))
    ids = torch.tensor([[22, 33, 44, 55, 66, 77]])
    rows = (Row(SCOPE, (Event("first", 0, 2, 1),)),)
    with torch.no_grad():
        full = m.forward_hidden(ids, rows=rows, num_loops=12)[0]
        left, cache, _ = m.forward_hidden(ids[:, :3], rows=rows, num_loops=12, use_cache=True)
        right = m.forward_hidden(ids[:, 3:], past_cache=cache)[0]
        torch.testing.assert_close(full, torch.cat([left, right], 1), atol=2e-5, rtol=2e-5)


def test_rendered_outcomes_are_verified_before_training():
    tok = DevelopmentalTokenizer.train(
        ["At the lamp I press red. The indicator is on."] * 20, vocab_size=512, min_frequency=2
    )
    row, events = trajectory(tok, 12)
    batch(tok, [(row, events)])
    first = events[0]
    for wrong in (
        replace(first, outcome=not first.outcome),
        replace(first, action="unseen"),
        replace(first, correction=True),
        replace(first, cue_end=first.end),
    ):
        with pytest.raises(ValueError, match="visible text"):
            batch(tok, [(row, (wrong, *events[1:]))])


def test_capacity_controls_preserve_accounting_cache_and_gradients():
    design = Architecture(
        sensory_only=True,
        channel_gate=True,
        mix_features=True,
        split_lora=True,
        shared_depth=True,
        condition_anchor=True,
    )
    model = scratch(design=design)
    assert model.counts()["inference_total"] == 1_999_497
    assert model.core.n_sensory_kv_heads == 2 and model.core.w_rel_sym is None
    grouped = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    assert len(set(grouped)) == len(grouped) == len(list(model.parameters()))
    ids = torch.tensor([[43, 67, 89, 90, 41, 42]])
    rows = (Row(SCOPE, (Event("one", 0, 3, 1), Event("two", 3, 6, 4))),)
    store = TokenIdEpisodicStore(max_episodes=2, key_dim=128)
    eid = store.add_episode("example", [67, 89, 90, 41])
    mem = pack_chunk_episodes(store, [[[eid]]], k_mem=4)
    with torch.no_grad():
        model.core.channel_scale.uniform_(-1, 1)
        model.core.scn.out.weight.normal_(std=0.01)
        model.cell.O.weight.normal_(std=0.01)
        encoded = model.encode_episodic_memory(mem)
        full = model.forward_hidden(ids, num_loops=4, rows=rows, encoded_mem=encoded)[0]
        head, cache, _ = model.forward_hidden(ids[:, :2], num_loops=4, rows=rows, encoded_mem=encoded, use_cache=True)
        tail = model.forward_hidden(ids[:, 2:], past_cache=cache, encoded_mem=encoded)[0]
        torch.testing.assert_close(torch.cat([head, tail], dim=1), full, atol=2e-5, rtol=2e-5)
    model.train()
    loss, _ = model.compute_loss(ids, ids.roll(-1, 1), num_loops=4, checkpoint_loops=True, mem_batch=mem, rows=rows)
    loss.backward()
    for p in (model.core.channel_scale, model.core.scn.out.weight, model.core.wv.weight, model.cell.P.weight):
        assert p.grad.isfinite().all() and p.grad.norm() > 0


def test_data_weight_moves_only_the_likelihood_and_rejects_excessive_motion():
    base = scratch()

    def linear(m):
        return sum(p.sum() for p in m.cell.parameters())

    default = MESU(base)
    scaled = MESU(base, data_weight=10)
    default.step("a", linear)
    scaled.step("a", linear)
    torch.testing.assert_close(scaled.params["O.weight"], default.params["O.weight"] * 10, rtol=1e-5, atol=0)
    assert torch.equal(default.sigma["O.weight"], scaled.sigma["O.weight"])
    with pytest.raises(ValueError):
        default.load_state_dict(scaled.state_dict())
    excessive = MESU(base, data_weight=1e7)
    with pytest.raises(FloatingPointError, match="excessive"):
        excessive.step("b", linear)
    assert excessive.updates == 0 and not excessive.params["O.weight"].any()


def test_antithetic_pairs_residuals_and_final_draw_rollback():
    opt = MESU(scratch(), pairs=2, prior_rms_floor=0.05)
    before = opt.state_dict()
    calls = []

    def objective(m):
        calls.append(m.cell.O.weight.detach().clone())
        return sum(p.sum() * 1e-5 for p in m.cell.parameters())

    def broken(m):
        result = objective(m)
        return result if len(calls) < 4 else result * torch.nan

    with pytest.raises(FloatingPointError):
        opt.step("a", broken)
    assert opt.updates == 0 and torch.equal(opt.rng.get_state(), before["rng"])
    for name, p in opt.params.items():
        assert torch.equal(p, before["mean"][name]) and not opt.mean_error[name].any()
    metrics = opt.step("a", objective)
    for a, b in zip(calls[:4], calls[4:], strict=True):
        assert torch.equal(a, b)
    assert torch.equal(calls[0], -calls[1]) and not torch.equal(calls[0], calls[2])
    assert metrics["draws"] == 4 and metrics["relative_motion"] > 0
    assert opt.mean_error["A.weight"].abs().max() > 0
    saved = opt.state_dict()
    clone = MESU(scratch(), pairs=2, prior_rms_floor=0.05)
    clone.load_state_dict(saved)
    assert clone.step("b", objective) == opt.step("b", objective)
    for k in opt.params:
        assert torch.equal(opt.params[k], clone.params[k])
        assert torch.equal(opt.mean_error[k], clone.mean_error[k])
    with pytest.raises(ValueError):
        MESU(scratch(), prior_rms_floor=0.05).load_state_dict(saved)
