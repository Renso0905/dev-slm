"""Controls for the contextual similarity pilot."""

from itertools import product

import pytest
import torch
from torch.nn import functional as F

from dev_slm_liquid.context_v4111 import Similarity, next_token_loss, repair
from dev_slm_liquid.relations_v419 import PredicateReader
from dev_slm_liquid.score_v4111 import PAIRS, cases
from dev_slm_liquid.study_v4111 import filtered, train


class Tokenizer:
    words = ("observe", "observed", "observes", "cat", "cats", "catted", "cattted")

    def encode_word(self, word):
        return (20 + self.words.index(word),)

    def decode(self, ids):
        return self.words[ids[-1] - 20]


def test_repair_keeps_existing_and_excludes_plural_only():
    table = PredicateReader(
        torch.tensor([99]), torch.tensor([1]), torch.eye(1, 48), torch.zeros(8192, dtype=torch.bool)
    )
    language = dict(keys=torch.tensor([[0, 0, 0, w] for w in (20, 21, 23, 24)]), vectors=torch.eye(4, 48))
    new = repair(Tokenizer(), language, table)
    assert new.index.tolist() == [20, 21, 22, 99]
    expected = F.normalize(language["vectors"][:2].mean(0), dim=0)
    torch.testing.assert_close(new.lookup(torch.tensor([20, 21, 22])), expected.expand(3, -1))
    torch.testing.assert_close(new.lookup(torch.tensor([99])), table.centers)
    assert repair(Tokenizer(), language, new) is new
    assert table.index.tolist() == [99]


def sample(device="cpu"):
    torch.manual_seed(111)
    verbs, args = F.normalize(torch.randn(2, 3, 5, 48, device=device), dim=-1).unbind(0)
    tokens = torch.tensor([[21, 22, 21, 22, 25]] * 3, device=device)
    return verbs, args, tokens, tokens != 25


def check_training(device):
    v, a, t, valid = sample(device)
    scorer = Similarity(True).to(device)
    loss = next_token_loss(scorer, v, a, t, valid)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in scorer.parameters())
    # Cropping all future events must leave the same average over valid positions.
    torch.testing.assert_close(loss, next_token_loss(scorer, v[:, :4], a[:, :4], t[:, :4], valid[:, :4]))
    # A first prediction has one previous token. It cannot copy itself or a later match.
    early = next_token_loss(scorer, v[:, :2], a[:, :2], t[:, :2], valid[:, :2])
    torch.testing.assert_close(early, -torch.tensor(0.1 / 8192, device=device).log())
    assert not torch.equal(scorer(v, a), scorer(v, -a))
    scorer.contextual = False
    torch.testing.assert_close(scorer(v, a), scorer(v, -a))
    assert scorer(v * 0, a).count_nonzero() == 0


def test_causal_gradients_and_verb_only_control():
    check_training("cpu")
    data = sample()
    _, verb = train(data, 1701, False)
    _, context = train(data, 1701, True)
    assert verb["initial"] == context["initial"]
    assert verb["updates"] == context["updates"] == 1
    assert verb["final"] != context["final"]


@pytest.mark.gpu
def test_cuda_scorer():
    check_training("cuda")


def test_corrupt_cache_fails_closed(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="Unverified"):
        filtered(None, bad)


def test_matched_transfer_pairs():
    for name, reverse, novel in product(PAIRS, (False, True), (False, True)):
        cols = list(cases(name, reverse, novel))
        assert len(cols) == 4
        for a, b, c, d in zip(*cols, strict=True):
            assert a.records == b.records != c.records == d.records
            assert a.answer == d.answer != b.answer == c.answer
            assert a.scope.split == "development"
            assert (PAIRS[name][0] in a.prompt.split()) != reverse
            assert ("thing" in a.prompt.split()) == novel


def test_stream_never_joins_stories_and_holds_out_families(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from dev_slm_liquid import study_v4111

    class Words:
        def encode_word(self, w):
            return (20 + words.index(w),)

    class Table:
        def lookup(self, x):
            return x[:, None].float().expand(-1, 48)

    words = ["kid", "found", "a", "boat", "the", "ran", "owns", "tree"]
    # No event may start in the previous story even if the article opens the next.
    doc1 = [0, 5]
    doc2 = [2, 7, 0, 6, 4, 7, 0, 1, 2, 3, 0, 1, 4, 7]
    monkeypatch.setattr(study_v4111, "BATCH", 1)
    monkeypatch.setattr(study_v4111, "STEPS", 1)
    data, stats = study_v4111.stream(
        Words(),
        SimpleNamespace(predicates=Table(), stories=Table()),
        words,
        np.array(doc1 + doc2),
        np.array([len(doc1), len(doc2)]),
    )
    assert stats["events"] == 2 and stats["targets"] == 1
    assert data[2][data[3]].tolist() == [23, 27]
    with pytest.raises(ValueError, match="No causal"):
        next_token_loss(Similarity(True), *data[:-1], torch.zeros_like(data[-1]))


def test_subject_intervention_and_score_denominators():
    from dev_slm_liquid.report_v4111 import senses, validate
    from dev_slm_liquid.score_v4111 import COUNT

    for swap in (0, 1):
        teacher, box = [senses(29200, swap, j) for j in (0, 1)]
        assert teacher.records == box.records and teacher.prompt != box.prompt and teacher.answer != box.answer
        assert f"The teacher grasped the {teacher.answer}." in teacher.records
        assert f"The box contained the {box.answer}." in box.records
    results = {
        f"{frame}/{direction}/{name}": dict(strict=COUNT, individual=[COUNT * 2] * 2)
        for frame, direction, name in product(("direct", "thing"), ("forward", "reverse"), PAIRS)
    }
    results.update({k: dict(strict=COUNT, responses=COUNT * 4) for k in ("literal", "unrelated", "absent")})
    validate(results)
    results["literal"]["responses"] -= 1
    with pytest.raises(ValueError, match="response"):
        validate(results)
