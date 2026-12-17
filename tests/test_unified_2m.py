"""The single scratch model, its memory boundaries and exact action likelihood."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from dev_slm.config import estimate_recursive_params
from dev_slm.eval.session import SessionReader
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.memory import TokenIdEpisodicStore, pack_chunk_episodes
from dev_slm.memory.association import pack_bound_evidence
from dev_slm.model.initialize import TIER, initialize
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.trainer import build_model_from_tier, main


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1701)
        return build_model_from_tier("m3", TIER).eval()


def evidence():
    store = TokenIdEpisodicStore(max_episodes=4, key_dim=128)
    a = store.add_episode("first", [40, 41, 40, 41])
    b = store.add_episode("second", [42, 43, 44, 45])
    return store, a, b


def test_exact_budget_and_round_trip(model, tmp_path):
    counts = estimate_recursive_params(model.cfg)
    assert sum(p.numel() for p in model.inference_parameters()) == counts["inference_total"] == 1_968_936
    assert sum(p.numel() for p in model.parameters()) == counts["train_total"] == 2_083_624
    assert counts["pointer"] == sum(p.numel() for p in model.pointer.parameters()) == 17_155
    partition = [id(p) for group in model.parameter_groups_for_optim() for p in group]
    assert len(set(partition)) == len(partition)
    assert set(partition) == {id(p) for p in model.parameters()}
    assert model.core.scn.layout == (0, 48, 20, 10)
    assert model.core.read_update.mode == "additive" and model.wm_refiner.rounds == 3
    assert model.cfg.memory_policy == "m4_m7" and model.cfg.mem_chunk_size == 128
    assert model.w_depth_q.shape == (7, 256) and model.exit_gate.shape == (8, 256)
    assert (model.exit_gate == 1).all() and not model.loop_embedding.any()
    assert model.rope.rotary_dim == 48 and len(model.mtp_heads) == 3
    path = tmp_path / "initial.pt"
    summary = initialize(path, 1701)
    saved, payload = load_checkpoint_model(path)
    assert payload["summary"] == summary and summary["steps"] == summary["total_tokens_seen"] == 0
    assert saved.cfg == model.cfg
    torch.testing.assert_close(saved.state_dict(), model.state_dict(), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        initialize(path, 1701)
    with pytest.raises(ValueError, match="8192"):
        build_model_from_tier("m3", TIER, vocab_size=4096)


def test_grouped_records_controls_and_empty_pools(model):
    store, a, b = evidence()
    batch = pack_bound_evidence(store, [[a, b]], chunk_size=128, k_mem=7, pad_id=2)
    src = model.encode_episodic_memory(batch).sources
    assert src.ids.tolist() == [[40, 41, 40, 41, 42, 43, 44]]
    assert src.origins[0, 4].tolist() == [0, b, 0, 0]
    assert src.pairs.sum() == 6 + 3 and not src.pairs[0, 3].any()
    assert not src.pairs[0, 1, 2]  # neither end alone can validate a span
    batch.origins[0, 0, 2, 3] = 1
    batch.unique_ep_ids[0, 5] = 3
    batch.unique_ep_ids[0, 6] = 272
    src = model.encode_episodic_memory(batch).sources
    assert not src.pairs[0, 0, 1] and not src.valid[0, 5:].any()
    h = torch.randn(1, 3, 256)
    route, token, spans = model.pointer.scores(h, src)
    for probs in (route, token, spans.flatten(2)):
        torch.testing.assert_close(probs.exp().sum(-1), torch.ones(1, 3))
    batch.origins.fill_(-1)
    batch.origins[0, 0, 0] = torch.tensor([0, a, 0, 0])
    src = model.encode_episodic_memory(batch).sources
    assert model.pointer.scores(h, src)[0].exp()[..., 2].eq(0).all()
    empty = model.encode_episodic_memory(replace(batch, chunk_tok_valid=torch.zeros_like(batch.chunk_tok_valid)))
    route = model.pointer.scores(h, empty.sources)[0].exp()
    assert route[0, 0].tolist() == [1.0, 0.0, 0.0]
    labels = torch.tensor([[40, -100, 41]])
    actual = model.pointer.log_likelihood(h, labels, empty, model.embedder)
    expected = -F.cross_entropy(model.embedder.project_logits(h)[0], labels[0], reduction="sum")
    torch.testing.assert_close(actual[0], expected)


def test_exact_sum_and_gradients_against_action_enumeration(model):
    store, a, _ = evidence()
    memory = model.encode_episodic_memory(pack_chunk_episodes(store, [[[a]]], k_mem=4))
    labels = torch.tensor([[40, 41, 40, 41]])
    h = torch.randn(1, 4, 256, requires_grad=True)
    src = memory.sources
    route, token, span = (p[0].exp() for p in model.pointer.scores(h, src))
    vocab = model.embedder.project_logits(h)[0].softmax(-1)
    source = src.ids[0].tolist()
    goal = labels[0].tolist()

    def enumerate_paths(t):
        if t == len(goal):
            return 1.0
        total = route[t, 0] * vocab[t, goal[t]] * enumerate_paths(t + 1)
        for i, value in enumerate(source):
            if value == goal[t]:
                total = total + route[t, 1] * token[t, i] * enumerate_paths(t + 1)
            for size in range(2, len(source) - i + 1):
                if source[i : i + size] == goal[t : t + size]:
                    total = total + route[t, 2] * span[t, i, size - 2] * enumerate_paths(t + size)
        return total

    reference = enumerate_paths(0).log()
    actual = model.pointer.log_likelihood(h, labels, memory, model.embedder, chunk_tokens=1)[0]
    torch.testing.assert_close(actual, reference)
    params = (h, *model.pointer.parameters())
    expected = torch.autograd.grad(reference, params, retain_graph=True)
    torch.testing.assert_close(torch.autograd.grad(actual, params), expected, atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_causal_cache_and_per_loop_state(model):
    store, a, b = evidence()
    mem = model.encode_episodic_memory(pack_chunk_episodes(store, [[[a, b]]]))
    ids = torch.tensor([[21, 22, 23, 24, 40, 41, 42]])
    model.loop_embedding.normal_(std=0.01)
    model.exit_gate.uniform_(0.9, 1.1)
    model.w_depth_q.normal_(std=0.01)
    model.core.read_update.out.weight.normal_(std=0.01)
    trace = []
    whole = model.forward_hidden(ids, num_loops=12, encoded_mem=mem, depth_trace=trace)[0]
    assert len(trace) == 13
    prefix, cache, _ = model.forward_hidden(ids[:, :4], num_loops=12, use_cache=True, encoded_mem=mem)
    torch.testing.assert_close(whole[:, :4], prefix, atol=2e-5, rtol=2e-5)
    assert [v.shape[1:] for v in cache.prelude_conv] == [(256, 3), (256, 3), (512, 3), (512, 3)]
    span, committed, _ = model.forward_hidden(ids[:, 4:], past_cache=cache, use_cache=True, encoded_mem=mem)
    torch.testing.assert_close(whole[:, 4:], span, atol=2e-5, rtol=2e-5)
    replay = []
    for step in ids[:, 4:].split(1, dim=1):
        h, cache, _ = model.forward_hidden(step, past_cache=cache, use_cache=True, encoded_mem=mem)
        replay.append(h)
    torch.testing.assert_close(span, torch.cat(replay, 1), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(committed.prelude_conv, cache.prelude_conv, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(committed.core_kvs, cache.core_kvs, atol=2e-5, rtol=2e-5)


@torch.no_grad()
def test_passage_permissions_and_duplicate_span_commit(model):
    class Tokenizer:
        reg_ids = (3, 4, 5, 6)
        pad_id, eos_id = 2, 1

        def token_to_id(self, text):
            return 272

        def encode(self, text):
            return [int(t) for t in text.split()]

        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))

    backend = TorchSlmEvalBackend(model, Tokenizer(), eval_loops=3)
    with backend.visible_passage([40, 41, 99, 40, 41], [True, True, False, True, True]):
        src = backend._encode_prompt_episodic_memory([50]).sources
        assert src.pairs.sum() == 2 and 99 not in src.ids
        scores = backend.score_continuations("50", [" 40 41", " 40", " 41 40 41"])
        for score, candidate in zip(scores, [" 40 41", " 40", " 41 40 41"], strict=True):
            assert score == pytest.approx(backend.score_continuations("50", [candidate])[0], abs=1e-4)
        model.pointer.router.bias.copy_(torch.tensor([-10.0, -10.0, 10.0]))
        assert backend.generate("50", max_new_tokens=4) == "40 41 40 41"
        assert [row["ids"] for row in backend.copy_trace] == [[40, 41], [40, 41]]
    assert backend._encode_prompt_episodic_memory([50]) is None


@pytest.mark.parametrize("channel", ["memory", "kv"])
@torch.no_grad()
def test_journal_correction_replaces_copy_source(tmp_path, model, channel):
    facts = ["jade meets amber.", "jade meets granite."]
    tok = DevelopmentalTokenizer.train(facts * 16, vocab_size=512, min_frequency=2)
    with SessionReader(model, tok, tmp_path / "journal.sqlite", recall_channel=channel, eval_loops=3) as reader:
        for version, fact in enumerate(facts, 1):
            reader.observe(fact, slot="note")
            with reader._read("jade"):
                mem = reader._encode_prompt_episodic_memory(tok.encode("jade"), "jade")
                src = mem.sources
                assert src.ids[src.valid].tolist() == tok.encode(fact)
                assert (src.origins[..., 3][src.valid] == version).all()
                assert bool(mem.chunk_tok_valid.any()) == (channel == "memory")
            assert not reader._spans


@torch.no_grad()
def test_chunk_ownership_and_label_boundaries(model):
    store, a, b = evidence()
    memory = model.encode_episodic_memory(pack_chunk_episodes(store, [[[a], [b]]], k_mem=4, chunk_size=4))
    hidden = torch.randn(1, 8, 256)
    labels = torch.tensor([[40, 41, 1, -100, 42, 43, 44, 45]])
    actual = model.pointer.log_likelihood(hidden, labels, memory, model.embedder, chunk_tokens=2)
    expected = 0
    for start, eid in [(0, a), (4, b)]:
        pool = model.encode_episodic_memory(pack_chunk_episodes(store, [[[eid]]], k_mem=4))
        expected += model.pointer.log_likelihood(
            hidden[:, start : start + 4], labels[:, start : start + 4], pool, model.embedder
        )
    torch.testing.assert_close(actual, expected)
    altered = labels.clone()
    altered[:, 4:] = 50
    first = model.forward_hidden(labels.clamp_min(0), encoded_mem=memory)[0]
    second = model.forward_hidden(altered.clamp_min(0), encoded_mem=memory)[0]
    torch.testing.assert_close(first[:, :4], second[:, :4])
    with pytest.raises(ValueError, match="reweighting"):
        model.compute_loss(labels.clamp_min(0), labels, ntp_weight_floor=torch.ones_like(labels), num_loops=2)
    with pytest.raises(SystemExit):
        main(["--shards-dir", "unused", "--out-dir", "unused", "--tier", TIER, "--use-freq-floor"])


def check_backward(model, device, length, loops):
    model.train().to(device)
    store, a, b = evidence()
    pools = [[a, b], []] * (length // 256) if length >= 256 else [[a, b], []]
    batch = pack_chunk_episodes(store, [pools], chunk_size=length // len(pools), target_episode_ids=[a]).to(device)
    x = torch.arange(length, device=device)[None] % 4 + 40
    x[:, 4:8] = torch.tensor([3, 4, 5, 6], device=device)
    labels = x.roll(-1, 1)
    labels[:, :7] = -100
    mtp = torch.stack([x.roll(-i, 1) for i in (2, 3, 4)], dim=1)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        loss, metrics = model.compute_loss(
            x,
            labels,
            mtp,
            num_loops=loops,
            mem_batch=batch,
            deep_supervision=True,
            jepa_weight=0.02,
            prefix_len=4,
            infonce_weight=0.1,
        )
    assert torch.isfinite(loss)
    assert {"sequence_loss", "infonce_loss", "deep_sup_loss", "jepa_loss"} <= metrics.keys()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert model.pointer.q_end.weight.grad.abs().sum() > 0


def test_all_paths_backward(model):
    check_backward(model, "cpu", 32, 4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_full_context_bf16_backward(model):
    check_backward(model, "cuda", 1024, 8)
