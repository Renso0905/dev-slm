"""Synthetic unit tests for the readout candidate. No real corpus or optimizer step."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from test_unified_2m import check_backward

from dev_slm.data.collator import build_prefix_lm_allow_mask
from dev_slm.data.development_stream import Observation, collate
from dev_slm.data.worlds import Book
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.library import Scope
from dev_slm.model.recursive import RecursiveSLM
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.trainer import development_loss
from dev_slm_readout import model
from dev_slm_readout.metrics import segment_loss, summarize
from dev_slm_readout.reader import LibraryReader, RecursiveReader


def test_identical_backbone_and_independent_projection():
    current = model.scratch()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1701)
        reference = RecursiveSLM(model.CONFIG)
    weights = current.state_dict()
    output = weights.pop("embedder.p_out.weight")
    torch.testing.assert_close(weights, reference.state_dict(), rtol=0, atol=0)
    assert output.shape == (64, 256)
    assert _fingerprint(current) == _fingerprint(model.scratch())
    assert model.counts()["inference_total"] == 1_985_320
    assert model.counts()["train_total"] == 2_100_008
    _, decay, _ = current.parameter_groups_for_optim()
    assert any(p is current.embedder.p_out.weight for p in decay)
    grouped = [id(p) for group in current.parameter_groups_for_optim() for p in group]
    assert len(grouped) == len(set(grouped)) == len(list(current.parameters()))
    h = torch.randn(2, 3, 256)
    e = current.embedder
    torch.testing.assert_close(e.project_logits(h), e.p_out(h) @ e.emb.weight.T)
    torch.testing.assert_close(
        e.project_logits(h, current.mtp_heads[0].weight), current.mtp_heads[0](h) @ e.emb.weight.T
    )
    x = torch.arange(40, 240)[None]
    with torch.inference_mode():
        logits = current.forward_logits(x, num_loops=8)[0]
        assert (logits.argmax(-1) == x).float().mean() < 0.05


def test_load_and_reject_damage(tmp_path, monkeypatch):
    from dev_slm.data.development_sources import sha

    tok = tmp_path / "fixture"
    tok.write_text("test")
    ck = tmp_path / "model.pt"
    monkeypatch.setattr(model, "TOKENIZER", sha(tok))
    summary = model.initialize(ck, tok)
    with pytest.raises(FileExistsError):
        model.initialize(ck, tok)
    loaded = model.setup(ck)[0]
    assert asdict(loaded.cfg) == asdict(model.CONFIG)
    assert _fingerprint(loaded) == summary["state_sha256"]
    payload = torch.load(ck, weights_only=True)
    payload["model_state_dict"]["embedder.p_out.weight"].zero_()
    torch.save(payload, ck)
    with pytest.raises(ValueError, match="drift"):
        model.load(ck)


@pytest.mark.parametrize("library", [True, False])
@torch.no_grad()
def test_queries_match_training(library):
    m = model.scratch()
    tok = DevelopmentalTokenizer.train(["amber meets jade."] * 32, vocab_size=512, min_frequency=2)
    store = TokenIdEpisodicStore(max_episodes=4, key_dim=128)
    eid = store.add_episode("amber", [42, 43, 44])
    prompt = [42, 44, 45, 46, 47]
    ids = torch.tensor([prompt + list(tok.reg_ids) + [48, 49]])
    batch = pack_chunk_episodes(store, [[[eid]]], k_mem=96)
    mask = torch.from_numpy(build_prefix_lm_allow_mask(ids.shape[1], len(prompt)))
    queries = []

    def capture(module, args, kwargs):
        queries.append(kwargs["query_ctx"].clone())

    hook = m.wm_refiner.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        m.compute_loss(
            ids, ids.roll(-1, 1), num_loops=2, attention_allow_mask=mask, mem_batch=batch, prefix_len=len(prompt)
        )
        if library:
            reader = LibraryReader(m, tok)
            manager = SimpleNamespace(tok=tok, pack=lambda *a, **kw: batch)
            with reader.reading(manager, object()):
                reader._encode_prompt_episodic_memory(prompt)
        else:
            reader = RecursiveReader(m, tok, episodic_store=store)
            reader._encode_selected(prompt, "amber", [eid])
        assert len(queries) == 2
        torch.testing.assert_close(*queries, atol=1e-5, rtol=1e-5)
    finally:
        hook.remove()


@pytest.mark.parametrize("loops", [2, 4])
@torch.no_grad()
def test_segment_accounting(loops):
    tok = SimpleNamespace(pad_id=0, eos_id=2, reg_ids=(3, 4, 5, 6))
    obs = Observation(
        Book(Scope("fixture", "train"), ()),
        tuple(range(100, 240)),
        "english",
        "prefix_lm",
        False,
        True,
        segments=((99, 98, 40, 41),),
    )
    b = collate([obs], tok)
    m = model.scratch()
    ref = development_loss(m, b, loops)[0]
    loss, row = segment_loss(m, b, loops)
    torch.testing.assert_close(ref, loss)
    health = summarize([row] * 4, loops)
    assert health["loss"] == pytest.approx(loss.item())
    assert health["eligible"]["router_span"] == 0 and "router_span" not in health
    rows = [dict(row, router_token=0.8, router_token_n=3), dict(row, router_token=0.4, router_token_n=1), row, row]
    assert summarize(rows, loops)["router_token"] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="Unreconciled"):
        summarize([dict(row, mtp=15.0)] * 4, loops)


def test_cpu_gradients():
    check_backward(model.scratch(), "cpu", 32, 4)


def test_held_dispatch_and_update(held_phase5u, monkeypatch):
    import pilot_readout

    monkeypatch.setattr(pilot_readout, "isolated", lambda: None)
    for action in ("start", "resume"):
        with pytest.raises(PermissionError, match="hold"):
            pilot_readout.dispatch(SimpleNamespace(action=action))
    with pytest.raises(PermissionError, match="hold"):
        pilot_readout.update(None, None, None, None, None)


def test_version_binding_and_zero_step_storage(tmp_path, monkeypatch):
    import pilot_readout
    from dev_slm.data.development_sources import sha
    from readiness5t.contract import ROOT, read
    from release5u.journal import Position
    from release5u.storage import save, verify

    tok = tmp_path / "fixture"
    tok.write_text("test")
    ck = tmp_path / "initial.pt"
    monkeypatch.setattr(model, "TOKENIZER", sha(tok))
    summary = model.initialize(ck, tok)
    spec = pilot_readout.stack(ck)
    # The approved stack describes the Windows capture. A fresh CI checkpoint
    # has its own file hash and its own seeded tensor stream on newer Torch.
    report = read(ROOT / "reports/unified_2m_readout.json")
    pinned = report["configuration"]
    assert spec == dict(pinned, initial=sha(ck))
    assert spec["tensors"] == report["validation"]["state"] and spec["stop"] == 31
    assert spec["initial"] == sha(ck) and spec["pilot_driver"] == sha(pilot_readout.__file__)
    runtime = model.setup(ck)
    assert _fingerprint(runtime[0]) == summary["state_sha256"] == _fingerprint(model.scratch())
    (tmp_path / "journal.jsonl").touch()
    contract = dict(spec, mode="frozen", tensors=summary["state_sha256"])
    pin = save(tmp_path, runtime, Position(weights=contract["tensors"]), contract, None)
    data = torch.load(tmp_path / (pin + ".pt"), weights_only=True)
    assert verify(data, runtime, contract) == 0
    with pytest.raises(ValueError):
        verify(data, runtime, dict(contract, mode="production"))
    with pytest.raises(ValueError):
        verify(data, runtime, dict(contract, tensors="0" * 64))


@pytest.mark.gpu
def test_deployment_tensor_identity():
    import pilot_readout
    from dev_slm.data.development_sources import sha
    from readiness5t.contract import ROOT, read

    ck = ROOT / "checkpoints/unified_readout/initial.pt"
    spec = pilot_readout.stack(ck)
    assert spec == read(ROOT / "reports/unified_2m_readout.json")["configuration"]
    _, summary = model.load(ck)
    assert spec["initial"] == sha(ck)
    assert spec["tensors"] == summary["state_sha256"] == _fingerprint(model.scratch())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_gradients():
    check_backward(model.scratch(), "cuda", 1024, 8)
