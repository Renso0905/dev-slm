"""Check the v6.4 game generator against decoded, matched pairs of opposite episodes."""

import pytest
import torch
from test_liquid_formats import Words, sample

from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v64_curriculum import ARMS, cells, curriculum, design, games, roles
from dev_slm_liquid.v64_eval import aggregate, copy_probe, probe_score, prompts
from dev_slm_liquid.v64_train import PIN_64, REFERENCE_63, order


def miniature():
    game = sample()["mixed"].view(12, 16, 60)
    return torch.cat((game, torch.full_like(game, 2200)), dim=1)


def test_paired_curriculum_and_role_consistency():
    tok = Words()
    rows = miniature()
    original = rows.clone()
    train = torch.arange(1000, 2000)
    held = torch.arange(2100, 2200)
    arms, stats = curriculum(tok, rows, 6301, train, held)
    assert torch.equal(rows, original)
    assert stats["remapped_pairs"] == 32 and stats["copy_pairs"] == 16 and stats["both_pairs"] == 8
    remap, copy, alphabet = design(8, 6301, train)
    assert copy.sum(1).tolist() == [4, 4, 2, 2, 2, 2, 0, 0]
    keep = torch.arange(len(rows)) % 6 < 4
    before = games(rows)[keep]
    for arm, batch in arms.items():
        assert torch.equal(batch[~keep], rows[~keep]) and torch.equal(batch[:, 16:], rows[:, 16:])
        assert not torch.isin(games(batch), held).any()
        changed = games(batch)[keep]
        assert torch.equal(changed[..., 4], before[..., 4])
        if arm != "remap":
            assert torch.equal(changed[~copy][..., 3], before[~copy][..., 3])
            for old, new in zip(before[copy], changed[copy], strict=True):
                seen = {}
                for t, key in enumerate(cells(roles(tok, old[0, :, :3])).tolist()):
                    seen.setdefault(key, old[:, t, 3])
                    assert torch.equal(new[:, t, 3], seen[key])
        else:
            assert torch.equal(changed[..., 3], before[..., 3])
        if arm != "copy":
            assert torch.equal(changed[~remap][..., :3], before[~remap][..., :3])
            for old, new, symbols in zip(before[remap], changed[remap], alphabet, strict=True):
                idx = roles(tok, old[..., :3])
                for j in range(4):
                    assert (new[..., :3][idx == j] == symbols[j]).all()
                assert torch.equal(new[..., :3][idx < 0], old[..., :3][idx < 0])
        else:
            assert torch.equal(changed[..., :3], before[..., :3])
    assert torch.equal(games(arms["both"])[..., :3], games(arms["remap"])[..., :3])
    assert torch.equal(games(arms["both"])[..., 3], games(arms["copy"])[..., 3])


def test_controlled_splits_and_counterbalanced_order():
    for j in range(3):
        assert sorted(order(i)[j] for i in range(6)) == sorted(ARMS * 2)
    train = torch.arange(1000, 2000)
    with pytest.raises(ValueError, match="Overlapping"):
        curriculum(Words(), miniature(), 6301, train, train[:4])
    with pytest.raises(ValueError, match="Reserved cue"):
        curriculum(Words(), miniature(), 6301, train, torch.tensor([Words().encode(" up")[0]]))


def test_substitutions_hold_semantics_fixed_and_copy_does_not_use_the_rule_answer():
    train = torch.arange(1000, 2000)
    held = torch.arange(2100, 2200)
    questions, targets = prompts(Words(), train, held)
    base = questions["original"]
    assert base.shape == (2400, 63)
    assert torch.isin(questions["held"], held).sum() == 2400 * 26
    assert not torch.isin(questions["train_pool"], held).any()
    assert torch.equal(questions["held"][:, 3:60:5], base[:, 3:60:5])
    orig, answers, mask = copy_probe(base)
    for ids in questions.values():
        copied, y, same = copy_probe(ids)
        assert torch.equal(y, answers) and torch.equal(mask, same)
        assert torch.equal(copied[:, 3:60:5], orig[:, 3:60:5])
        assert (copied[:, 3:60:5][same].view(-1, 3) == y[:, None]).all()
        assert (y != targets).all() and (y[::2] != y[1::2]).all()
        assert (copied[:, 3:60:5] == base[:, 3:60:5].gather(1, same.long().argmax(1)[:, None]))[same].all()


def test_groups_require_all_eight_answers():
    correct = torch.ones(2400, dtype=torch.bool)
    correct[[0, 1, 8, 2399]] = False
    row = probe_score(correct, torch.zeros(2400))
    assert row["words"] == 2396 and row["pairs"] == 1197 and row["groups"] == 297
    assert row["by_alphabet"] == [10] + [12] * 23 + [11]
    with pytest.raises(ValueError, match="Incomplete seed set"):
        aggregate([])


def test_pinned_experiment_reuses_all_six_starts_and_only_changes_games():
    pin = read(PIN_64)
    assert pin["train_pool"] != pin["held_pool"]
    for (_, seed), item, ref in zip(PLAN, pin["seeds"], read(REFERENCE_63)["records"], strict=True):
        assert item["seed"] == seed == ref["seed"]
        assert item["stats"] == dict(
            conditional_pairs=8192,
            remapped_pairs=4096,
            copy_pairs=2048,
            both_pairs=1024,
            alphabets=4096,
            cue_count=1000,
        )
        assert set(item["arms"]) == set(ARMS)
        streams = {ref["plan"]["stream"]}
        for arm, info in item["arms"].items():
            streams.add(info["stream"])
            assert info == dict(ref["plan"], stream=info["stream"], curriculum=arm, baseline=ref["fingerprint"])
        assert len(streams) == 4
