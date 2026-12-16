"""M12 depth-only memory state, gradients, checkpoint compatibility and CUDA replay."""

import hashlib
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dev_slm.config import RECURSIVE_M3_TIERS, RecursiveSlmConfig, estimate_recursive_params
from dev_slm.eval.m10_diagnostics import forward_per_loop_last_logits
from dev_slm.eval.m12 import (
    TASKS,
    WORLD_SEED,
    WORLDS,
    common_evidence,
    conditions,
    disabled_comparison,
    export_reader,
    fixed_comparison,
    intervention,
    verify,
)
from dev_slm.eval.read_replay import BranchOff, Replay
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.model import RecursiveSLM
from dev_slm.model.cooperation import ReadState, ReadUpdate
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import attach_read_update, train
from dev_slm.train.optim import HybridMuonAdamW

BASE = RECURSIVE_M3_TIERS["M3-10M-V8K"]


def tiny(mode="off", vocab=256):
    return RecursiveSLM(
        RecursiveSlmConfig(
            tier="tiny-m12",
            d_model=64,
            d_emb=16,
            d_ff=128,
            n_q_heads=2,
            n_kv_heads=1,
            lora_rank=4,
            head_dim=32,
            vocab_size=vocab,
            max_seq_len=256,
            use_gated_attention=True,
            use_context_gated_lora=True,
            use_canon_layers=True,
            use_loop_attn_res=True,
            use_null_mem_bias=True,
            read_mode=mode,
        )
    )


def batch(device="cpu", other=False):
    store = TokenIdEpisodicStore(max_episodes=2)
    store.add_episode("first", [8, 9, 10] if not other else [14, 15, 16])
    store.add_episode("second", [5, 6, 7, 8])
    return pack_chunk_episodes(store, [[[0, 1]]], chunk_size=64, k_mem=12, pad_id=2).to(device)


@pytest.mark.parametrize("mode", ["cooperative", "additive"])
def test_read_accounting_and_exact_upgrade(mode, tmp_path):
    cfg = replace(BASE, read_mode=mode)
    model = RecursiveSLM(cfg)
    counts = estimate_recursive_params(cfg)
    assert counts["read_params"] == 50176
    assert counts["inference_total"] == sum(p.numel() for p in model.inference_parameters()) == 9918468
    assert counts["train_total"] == sum(p.numel() for p in model.parameters())
    assert model.prelude.read_update is model.coda.read_update is None
    torch.manual_seed(22)
    model = tiny().eval()
    tokens = torch.randint(3, 255, (1, 8))
    memory = batch()
    with torch.no_grad():
        ref = model.forward_logits(tokens, mem_batch=memory, num_loops=4)[0]
        attach_read_update(model, mode)
        assert torch.equal(ref, model.forward_logits(tokens, mem_batch=memory, num_loops=4)[0])
        torch.nn.init.normal_(model.core.read_update.out.weight, std=0.12)
        actual = model.forward_logits(tokens, mem_batch=memory, num_loops=4)[0]
        assert not torch.equal(actual, ref)
        # Save and reload without any special inference switches.
        path = tmp_path / "read.pt"
        torch.save(
            dict(arch="m3", tier=model.cfg.tier, model_cfg=asdict(model.cfg), model_state_dict=model.state_dict()), path
        )
        restored, _ = load_checkpoint_model(path)
        assert torch.equal(actual, restored.forward_logits(tokens, mem_batch=memory, num_loops=4)[0])
    ids = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    branch = model.core.read_update
    opt = HybridMuonAdamW(model, lr=6e-5, new_branch=branch, branch_lr_mult=10)
    fast = {id(p) for group in opt.adamw.param_groups if group.get("lr_scale") == 10 for p in group["params"]}
    assert fast == {id(p) for p in branch.parameters()}


def test_interaction_and_retained_history_are_distinct():
    torch.manual_seed(13)
    coop = ReadUpdate(64, "cooperative")
    add = ReadUpdate(64, "additive")
    add.load_state_dict(coop.state_dict())
    q = torch.randn(2, 2, 5, 32)
    e = torch.randn_like(q)
    assert torch.equal(add(q, torch.zeros_like(e), None), coop(q, torch.zeros_like(e), None))
    state = coop(q, e, None)
    assert not torch.equal(state, add(q, e, None))
    assert not torch.equal(state, coop(q, e, state))
    assert not torch.equal(state, coop(q, e.flip(0), None))
    assert torch.equal(coop.steer(q, ReadState(state)), q)
    torch.nn.init.normal_(coop.out.weight)
    assert torch.equal(coop.steer(q, ReadState()), q)
    delta = coop.steer(q, ReadState(state)) - q
    assert 0 < delta.abs().max() <= 1.000001


@torch.no_grad()
def test_no_leakage_across_calls_tokens_or_first_pass():
    torch.manual_seed(31)
    model = tiny("cooperative").eval()
    x = torch.randint(3, 255, (1, 12))
    mem = model.encode_episodic_memory(batch())
    first = model.forward_logits(x, num_loops=1, encoded_mem=mem)[0]
    no_mem = model.forward_logits(x, num_loops=4)[0]
    torch.nn.init.normal_(model.core.read_update.out.weight, std=0.2)
    assert torch.equal(first, model.forward_logits(x, num_loops=1, encoded_mem=mem)[0])
    assert torch.equal(no_mem, model.forward_logits(x, num_loops=4)[0])
    full = model.forward_logits(x, num_loops=4, encoded_mem=mem)[0]
    assert not torch.equal(full, model.forward_logits(x, num_loops=4, mem_batch=batch(other=True))[0])
    assert torch.equal(full, model.forward_logits(x, num_loops=4, encoded_mem=mem)[0])
    pre, cache, _ = model.forward_logits(x[:, :8], num_loops=4, encoded_mem=mem, use_cache=True)
    tail = model.forward_logits(x[:, 8:], past_cache=cache, encoded_mem=mem)[0]
    torch.testing.assert_close(full, torch.cat([pre, tail], 1), atol=4e-5, rtol=4e-5)
    by_loop, _ = forward_per_loop_last_logits(
        model, x, attention_allow_mask=None, enc_mem=mem, record_loops=(1, 4), use_bf16=False
    )
    torch.testing.assert_close(by_loop[4], full[:, -1], atol=4e-5, rtol=4e-5)


@pytest.mark.parametrize("loss_path", [False, True])
def test_gradient_checkpoint_recomputes_each_pass_with_its_own_state(loss_path):
    torch.manual_seed(97)
    model = tiny("cooperative").train()
    torch.nn.init.normal_(model.core.read_update.out.weight, std=0.15)
    x = torch.randint(3, 255, (1, 12))

    def backward(ckpt):
        model.zero_grad(set_to_none=True)
        kw = dict(num_loops=5, mem_batch=batch(), checkpoint_loops=ckpt)
        if loss_path:
            loss = model.compute_loss(x, x.roll(-1, 1), **kw)[0]
        else:
            h = model.forward_hidden(x, **kw)[0]
            loss = model.embedder.project_logits(h).square().mean()
        loss.backward()
        return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    a, b = backward(False), backward(True)
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], atol=1e-5, rtol=1e-4)
    for name, _ in model.core.read_update.named_parameters():
        assert a["core.read_update." + name].norm() > 0


def test_invalid_combination_rejected_before_training(tmp_path):
    for cfg in (
        replace(BASE, read_mode="unknown"),
        replace(BASE, read_mode="additive", scn_percent=50),
        replace(BASE, read_mode="cooperative", wm_rounds=1),
    ):
        with pytest.raises(ValueError):
            cfg.validate()
    output = tmp_path / "unused"
    for bad in (dict(scn_percent=25), dict(scratch_2m=True), dict(read_lr_mult=0), dict(integrated=False)):
        with pytest.raises(ValueError, match="M12"):
            train(output, read_mode="cooperative", **bad)
    assert not output.exists()


@torch.no_grad()
def test_frozen_interventions_are_local_and_restore_after_an_exception():
    torch.manual_seed(17)
    model = tiny("cooperative").eval()
    branch = model.core.read_update
    torch.nn.init.normal_(branch.out.weight, std=0.14)
    x = torch.randint(3, 255, (1, 10))
    mem = model.encode_episodic_memory(batch())

    def run():
        return model.forward_logits(x, num_loops=5, encoded_mem=mem)[0]

    ref = run()
    for name in ("off", "no_products", "one_step"):
        with pytest.raises(RuntimeError, match="interrupted"), intervention(model, name):
            assert not torch.equal(ref, run())
            raise RuntimeError("interrupted")
        assert model.core.read_update is branch and branch.mode == "cooperative"
        assert not branch._forward_pre_hooks
        assert torch.equal(ref, run())


def test_m12_world_pairs_and_four_way_counts_are_distinct():
    perfect = np.ones((WORLDS, 4))
    mixed = perfect.copy()
    mixed[:, 2] = 0.0
    scores = fixed_comparison(dict.fromkeys(TASKS, mixed), dict.fromkeys(TASKS, perfect))
    assert scores["two"]["pairs"] == WORLDS
    assert scores["two"]["all_four"] == scores["cube_time"]["all_four"] == 0
    assert scores["two"]["delta_pp"] == -50 and scores["cube_opp"]["delta_pp"] == -100
    assert scores["two"]["ties"] == WORLDS
    with pytest.raises(ValueError):
        fixed_comparison(dict.fromkeys(TASKS, mixed[:-1]), dict.fromkeys(TASKS, perfect))


def test_m12_provenance_checks():
    cfg = dict(read_mode="cooperative", read_lr_mult=10, seed=1701, total_steps=512)
    training = dict(
        config=cfg, inference_params=9918468, total_tokens_seen=1572864, curriculum=dict(mode="bound", cue_version=2)
    )
    record = dict(training=training, checkpoint="a", protocol=dict(tokenizer="b"))
    probe = dict(
        checkpoint="a",
        tokenizer="b",
        read_mode="cooperative",
        seed=WORLD_SEED,
        worlds=WORLDS,
        query_delta_rms=[0.0] * 8,
        margins=dict.fromkeys(conditions("cooperative")),
    )
    verify(record, probe, "cooperative")
    for change in (
        dict(checkpoint="stale"),
        dict(read_mode="additive"),
        dict(query_delta_rms=[0] * 7),
        dict(margins={}),
        dict(worlds=1),
    ):
        with pytest.raises(ValueError):
            verify(record, {**probe, **change}, "cooperative")


def test_evidence_replay_verifies_own_prediction_before_swapping(monkeypatch):
    episode = SimpleNamespace(prompt="prompt", choices=("one", "two"), target_index=1, chain_id="test", item_id="item")
    trial = ("prompt", ("one", "two"), 1, "test", "item")
    row = dict(trial=hashlib.sha256(repr(trial).encode()).hexdigest(), prediction=0, groups=[[0]], kind="mutual", hop=1)
    ref = dict(row, prediction=1, groups=[[1]])
    replay = Replay(None, None, [row, row], [row, ref])
    monkeypatch.setattr(replay, "_build_prompt", lambda ep: ep.prompt)
    seen = []

    def predict(prompt, choices, record):
        seen.append(record["groups"])
        return record["groups"][0][0]

    monkeypatch.setattr(replay, "_predict", predict)
    assert replay.select_choice(episode) == 0
    assert not seen
    assert replay.select_choice(episode) == 1
    assert seen == [[[0]], [[1]]] and replay.changed == 1
    assert [r["correct"] for r in replay.rows] == [0, 1]
    replay.rows.clear()
    replay.candidate = [dict(row, prediction=1)]
    replay.reference = [ref]
    with pytest.raises(ValueError, match="reproduce"):
        replay.select_choice(episode)


def test_full_ablation_needs_same_checkpoint_and_explicit_protocol():
    row = dict(trial="a", chain_id="test", kind="mutual", hop=1, correct=0)
    intact = dict(protocol=dict(mode="B"), checkpoint="ckpt", dense_keys="keys", rows=[row])
    baseline = dict(training=dict(inference_params=9868292), rows=[row])
    disabled = dict(
        intact,
        protocol=dict(mode="B", read_update_disabled=True),
        active_parameters=9868292,
        rows=[dict(row, correct=1)],
    )
    assert disabled_comparison(disabled, intact, baseline)["vs_intact"]["combined"]["wins"] == 1
    for change in (
        dict(checkpoint="wrong"),
        dict(dense_keys="wrong"),
        dict(protocol=intact["protocol"]),
        dict(active_parameters=9918468),
    ):
        with pytest.raises(ValueError):
            disabled_comparison({**disabled, **change}, intact, baseline)


@torch.no_grad()
def test_export_matches_disabled_reader_and_preserves_source(tmp_path):
    model = tiny("cooperative").eval()
    torch.nn.init.normal_(model.core.read_update.out.weight, std=0.1)
    run, output = tmp_path / "run", tmp_path / "export"
    run.mkdir()
    state = model.state_dict()
    torch.save(
        dict(
            arch="m3",
            tier="tiny",
            model_cfg=asdict(model.cfg),
            model_state_dict=state,
            summary=dict(inference_params=sum(p.numel() for p in model.inference_parameters())),
        ),
        run / "checkpoint_final.pt",
    )
    np.savez(run / "episodic_keys.npz", ids=np.array([0]), keys=np.ones((1, 128)))
    export_reader(run, output)
    reloaded, ckpt = load_checkpoint_model(output / "checkpoint_final.pt")
    source, _ = load_checkpoint_model(run / "checkpoint_final.pt")
    assert source.core.read_update is not None and reloaded.core.read_update is None
    assert ckpt["summary"]["export"]["trained_mode"] == "cooperative"
    assert ckpt["summary"]["inference_params"] == sum(p.numel() for p in reloaded.inference_parameters())
    x = torch.randint(3, 255, (1, 10))
    with intervention(model, "off"):
        assert torch.equal(
            model.forward_logits(x, num_loops=4, mem_batch=batch())[0],
            reloaded.forward_logits(x, num_loops=4, mem_batch=batch())[0],
        )
    with pytest.raises(FileExistsError):
        export_reader(run, output)


def test_common_evidence_rejects_swapped_checkpoints(tmp_path):
    records = {name: dict(checkpoint=name) for name in ("p0", "additive", "cooperative")}
    (tmp_path / "additive-replay.json").write_text('{"checkpoint":"cooperative","reference":"p0"}', encoding="utf8")
    (tmp_path / "additive-off.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="Stale evidence"):
        common_evidence(tmp_path, records)


def test_disabled_branch_uses_own_evidence_and_checks_eager_reader(monkeypatch):
    episode = SimpleNamespace(prompt="prompt", choices=("one", "two"), target_index=1, chain_id="test", item_id="item")
    trial = ("prompt", ("one", "two"), 1, "test", "item")
    row = dict(trial=hashlib.sha256(repr(trial).encode()).hexdigest(), prediction=0, groups=[[0]], kind="mutual", hop=1)
    eager = object()
    replay = BranchOff(None, None, [row, row], eager)
    monkeypatch.setattr(replay, "_build_prompt", lambda ep: ep.prompt)
    seen = []

    def predict(prompt, choices, record, reader=None):
        assert record is row
        seen.append(reader)
        return int(reader is None)

    monkeypatch.setattr(replay, "_predict", predict)
    assert replay.select_choice(episode) == replay.select_choice(episode) == 1
    assert seen == [None, eager, None]
    assert replay.agreement == [1]
    assert [r["correct"] for r in replay.rows] == [1, 1]


@pytest.mark.gpu
@torch.no_grad()
def test_graph_replay_resets_prefill_and_choice_state():
    torch.manual_seed(44)
    tok = DevelopmentalTokenizer.train(
        ["otter meets falcon. falcon meets robin."] * 16, vocab_size=512, min_frequency=2
    )
    model = tiny("cooperative", tok.vocab_size).cuda().eval()
    torch.nn.init.normal_(model.core.read_update.out.weight, std=0.16)
    backend = TorchSlmEvalBackend(model, tok, device="cuda", eval_loops=5, use_cuda_graph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m1 = model.encode_episodic_memory(batch("cuda"))
        m2 = model.encode_episodic_memory(batch("cuda", True))

    def score(mem):
        return backend._score_continuations_cuda_graph([7, 8, 9, 10], [[13, 8, 11], [15, 6, 11]], mem)

    ref = score(m1)
    assert ref is not None and score(m2) != ref
    assert score(m1) == ref
    # A separate eager pass scores the same entire continuations with causal tails.
    seq, prefix_mask = backend._build_prefix_ids_and_mask([7, 8, 9, 10])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, cache, _ = model.forward_logits(
            seq, attention_allow_mask=prefix_mask, num_loops=5, encoded_mem=m1, use_cache=True
        )
        answers = torch.tensor([[13, 8, 11], [15, 6, 11]], device="cuda")
        tail, _, _ = model.forward_logits(
            answers[:, :-1], past_cache=cache.expand_batch(2), encoded_mem=m1.expand_batch(2)
        )
        joined = torch.cat([logits[:, -1:].expand(2, -1, -1), tail], 1)
        eager = joined.float().log_softmax(-1).gather(2, answers.unsqueeze(-1)).sum((1, 2))
    torch.testing.assert_close(torch.tensor(ref), eager.cpu(), rtol=0.01, atol=0.1)
    runner = backend._graph_runner
    for bucket in [*runner._prefill_cache.values(), *runner._tail_cache.values()]:
        assert bucket._read_buffer is not None
        bucket._read_buffer.fill_(float("nan"))
    assert score(m1) == ref
    model.core.read_update.out.weight.zero_()
    assert score(m1) != ref
