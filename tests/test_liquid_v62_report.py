"""Check that evidence diagnostics and model selection follow the fixed protocol."""

from copy import deepcopy

import pytest
import torch
from test_liquid_v49 import fixture

from dev_slm_liquid.balance_probe import PRIMARY, fresh
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_balanced_train import REFERENCE
from dev_slm_liquid.v62 import CANDIDATES, Context6
from dev_slm_liquid.v62_eval import HISTORY, matching_outcomes
from dev_slm_liquid.v62_report import check, rank


def test_cues_include_mixed_vocabulary_pairs():
    masks = [matching_outcomes(fresh(k, seed=600013, split="confirm")) for k in PRIMARY]
    assert all(torch.equal(m, masks[0]) for m in masks)
    for m in masks:
        assert torch.equal(m[::2], m[1::2])
        assert torch.all(m[::2].reshape(12, 4, 12).sum(1) == 1)


def test_selection_breaks_ties_in_protocol_order():
    scores = {name: dict(groups=5, wheels=1, nll=2) for name in CANDIDATES}
    assert rank(scores) == CANDIDATES[0]
    scores["requery"]["nll"] = 1
    assert rank(scores) == "requery"
    scores["delta"]["wheels"] = 2
    assert rank(scores) == "delta"
    scores["eight"]["groups"] = 6
    assert rank(scores) == "eight"


def test_reference_replay_rejects_wrong_split():
    old = read(REFERENCE)
    previous = read(HISTORY)
    row = deepcopy(old["seeds"]["1701"]["arms"]["3M.mixed"])
    row.update(held=old["held"], diagnostic=dict(correct=187, opposite=195, other=2))
    check(row, 1701, "3M", old, previous)
    with pytest.raises(ValueError, match="panel"):
        check(dict(row, held={}), 1701, "3M", old, previous)


def test_feedback_requeries_only_the_evolving_query():
    model = Context6.build(fixture(), "requery").neural
    x = torch.randn(2, 9, 256)
    with torch.no_grad():
        before, after = [], []
        model.core(x, 4, trace=lambda d, p: before.append(p))
        model.core.feedback.fill_(1)
        model.core(x, 4, trace=lambda d, p: after.append(p))
    assert len(before) == len(after) == 4
    assert torch.equal(before[0], after[0])
    assert torch.equal(before[0], before[-1])
    assert not torch.equal(after[0], after[-1])
    assert all(torch.count_nonzero(p.triu(1)) == 0 for p in after)
