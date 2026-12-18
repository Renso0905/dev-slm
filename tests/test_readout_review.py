"""Compare all reported counts with the exhaustive evaluator on the same development worlds."""

from types import SimpleNamespace

import pytest
import torch

import readout_review as fast
from dev_slm.data.worlds import WorldGenerator
from dev_slm.eval import development_review as original
from dev_slm.eval.world_probes import primary
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.development import SKILLS, seed
from dev_slm_readout.model import scratch


@pytest.mark.parametrize("paired,pattern", [(True, "miss"), (True, "pass"), (True, "mixed"), (False, "mixed")])
def test_every_skill_and_level(monkeypatch, paired, pattern):
    def score(reader, probe, *, calls, rank):
        assert calls == 4 and rank is False
        reader.count += 1
        key = seed(probe.request.prompt, probe.variant, probe.expected)
        correct = pattern == "pass" or (pattern == "mixed" and key % 5 < 3)
        return dict(correct=correct, answer_ids=len(reader.tokenizer.encode(probe.expected))), None

    monkeypatch.setattr(original, "trial", score)
    monkeypatch.setattr(fast, "trial", score)
    reader = SimpleNamespace(tokenizer=SimpleNamespace(encode=str.split), skill="fixture", count=0)
    savings = 0
    for i in range(len(SKILLS)):
        for level in range(3):
            args = (reader, 420 + i, i, level, 4, paired)
            reader.count = 0
            expected = original.measure(*args)
            full = reader.count
            reader.count = 0
            assert fast.measure_exact(*args) == expected
            assert 0 < reader.count <= full
            savings += full - reader.count
    if pattern == "pass":
        assert savings == 0
    else:
        assert savings > 0


def test_later_slices_still_count(monkeypatch):
    # A miss can settle the entire family while another subgroup still passes.
    reader = SimpleNamespace(tokenizer=SimpleNamespace(encode=str.split), skill="composition")

    def score(reader, probe, *, calls, rank):
        answer = probe.expected
        return dict(correct=probe.family == "links_2", answer_ids=len(answer.split())), None

    monkeypatch.setattr(original, "trial", score)
    monkeypatch.setattr(fast, "trial", score)
    result = fast.measure_exact(reader, 12, 6, 0, 64)
    assert result == original.measure(reader, 12, 6, 0, 64)
    assert result["names"] == [0, 64]
    assert result["slices"]["depth/2"] == [128, 128]
    assert result["slices"]["depth/0"] == [0, 128]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_rank_reuses_only_this_trials_prefill(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    tok = DevelopmentalTokenizer.train(["amber meets jade."] * 32, vocab_size=512, min_frequency=2)
    model = scratch().to(device)
    probe = next(primary(WorldGenerator(27, "development").world(0, 0)))
    prefills = []
    scores = []
    base = fast.LibraryReader._pointer_prefill
    rank = fast.LibraryReader.rank

    def record(self, ids, mask, memory):
        prefills.append(ids.shape)
        return base(self, ids, mask, memory)

    def ranking(self, *args):
        result = rank(self, *args)
        scores.append(result)
        return result

    monkeypatch.setattr(fast.LibraryReader, "_pointer_prefill", record)
    monkeypatch.setattr(fast.LibraryReader, "rank", ranking)
    reader = fast.RankedReader(model, tok, loops=8)
    reference, trace = fast.trial(reader, probe, calls=4, rank=True)
    assert len(prefills) == 2
    for count in (3, 4):
        row, new_trace = reader.ranked_trial(probe)
        assert len(prefills) == count
        assert reader._prefix is None and reader._selection is None
        assert scores[-1] == scores[0] and trace == new_trace
        for k in reference.keys() - {"seconds", "index_seconds"}:
            assert row[k] == reference[k]

    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupt")

    monkeypatch.setattr(reader, "rank", interrupted)
    with pytest.raises(RuntimeError, match="interrupt"):
        reader.ranked_trial(probe)
    assert reader._prefix is None and reader._selection is None
