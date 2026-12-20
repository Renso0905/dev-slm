"""Controls for the matched v4.1.2 follow-up."""

from dataclasses import replace

import pytest
import torch

from dev_slm.data.worlds import DOMAINS
from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.contexts import Bank, Slot
from dev_slm_liquid.pair_probe import coverage
from dev_slm_liquid.progression import decode, progression
from dev_slm_liquid.report_probe import SCREENS, check_run
from dev_slm_liquid.restore_probe import choose, exact_read
from dev_slm_liquid.score_v412 import heldout, predict
from dev_slm_liquid.study_v412 import LONG, PROBES, SHORT, buttons, facts, fresh, probe_rows, validate_facts
from dev_slm_liquid.supplied import COLORS, ITEMS, PEOPLE
from dev_slm_liquid.verify_actions import EXTRA_NOUNS


def test_matched_stream():
    seen = set()
    total = 0
    for i in range(200):
        a = buttons(i, False)
        assert a == probe_rows("mixed4", i, "buttons")
        b = probe_rows("wide", i, "buttons")
        assert len({e.device for e in b}) == 2
        for x, y in zip(a, b, strict=True):
            seen.add(y.device)
            assert (x.device == "wagon") == (y.device in LONG)
            assert (x.correct, x.panel, x.scope) == (y.correct, y.panel, y.scope)
            assert [v.button for v in x.history] == [v.button for v in y.history]
            assert [v.lit for v in x.history] == [v.lit for v in y.history]
            assert {v.button for v in y.history if v.device == y.device and v.lit} == {y.correct}
        old = facts(i, False)
        mixed = probe_rows("mixed4", i, "facts")
        assert old == probe_rows("wide", i, "facts")
        validate_facts(mixed)
        assert [r.answer for r in old] == [r.answer for r in mixed]
        n = sum(len({v.split()[1] for v in r.records if " is " not in v}) == 2 for r in mixed)
        assert n == (2, 4, 4, 6)[i // 50]
        total += n
        if i % 17 == 0:
            for arm in ("mul16", "add16", "mixed16"):
                assert b == probe_rows(arm, i, "buttons")
                assert mixed == probe_rows(arm, i, "facts")
    assert total == 800
    assert len(seen) == 16 and seen == set(SHORT + LONG)
    assert seen.isdisjoint(EXTRA_NOUNS)
    assert seen.isdisjoint(x.noun for x in DOMAINS["development"])
    with pytest.raises(ValueError):
        probe_rows("wide", 200, "facts")


def test_invalid_scorecards_fail_closed():
    stats = dict(arm="wide", seed=1701, parameters=1999359, steps=400, stream="expected")
    group = {name: {"stats": stats.copy()} for name in SCREENS}
    with pytest.raises(ValueError, match="Incomplete"):
        check_run({}, "wide", 1701, {}, {})
    with pytest.raises(ValueError, match="budget"):
        check_run(group, "wide", 1701, {"wide": "other"}, {})
    with pytest.raises(ValueError, match="budget"):
        check_run(group, "wide", 1701, {"wide": "expected"}, {"steps": 401})
    group["detail"]["stats"]["fingerprint"] = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        check_run(group, "wide", 1701, {"wide": "expected"}, {})


def test_pair_holdout_is_based_only_on_training_exposure():
    rows = list(coverage())
    assert len({frozenset(pair) for pair, _, _ in rows}) == len(rows) == 120
    assert sum(n for _, _, n in rows) == 200
    assert sum(n == 0 for _, _, n in rows) == 26
    assert all(n == 0 for (a, b), _, n in rows if a in LONG and b in LONG)


@torch.no_grad()
def test_equal_initialization_and_normalized_control():
    ref = fresh("v412", 1701)
    for name in PROBES:
        model = fresh(name, 1701)
        assert model.counts()["inference_total"] == 1999359
        for k, v in ref.state_dict().items():
            assert torch.equal(model.state_dict()[k], v)
    model = fresh("add16", 1701)
    x = torch.randn(6, 256)
    k = model.cell.address(x, (0, 1), (2, 3))
    x[0] *= 10
    x[2] *= 5
    x[3:] += 120
    torch.testing.assert_close(k, model.cell.address(x, (0, 1), (2, 3)), rtol=1e-5, atol=1e-5)
    assert not torch.allclose(k, ref.cell.address(x, (0, 1), (2, 3)))


def test_selection_controls_and_no_mutation():
    bank = Bank(Scope("context", "development"))
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.8, 0.6])
    bank.active = 1
    bank.slots = {i: Slot(h=key, trace=None, prototype=key, signature=((50 + i,), ())) for i, key in enumerate((a, b))}
    assert bank.match(a) == (1, True)
    assert choose(bank, a, bonus=0.1, margin=0.15) == 1
    assert choose(bank, a, bonus=0, margin=0.15) == 0
    assert choose(bank, a, bonus=0.1, margin=0) == 0
    assert choose(bank, -a, bonus=0, margin=0) == 1
    assert exact_read(bank, (50,), a)[0] == 0
    assert exact_read(bank, (52,), a)[0] == 1
    assert bank.active == 1 and bank.cursor == 0
    bank.slots[1] = replace(bank.slots[1], signature=((50,), ()))
    assert exact_read(bank, (50,), a)[0] == 1


@torch.inference_mode()
def test_path_progression_does_not_receive_targets():
    lines = [f"The {w} has the {w}. The {w} saw the {w}. The {w} is {w}.\n" for w in (*PEOPLE, *COLORS, *ITEMS)]
    tok = DevelopmentalTokenizer.train(lines * 5, vocab_size=1024, min_frequency=2)
    model = fresh("mixed16", 1701).eval()
    fp = _fingerprint(model)
    rows = heldout(3)["competition"]
    word, paths, _ = decode(model, tok, rows, False)
    assert torch.equal(word, predict(model, tok, rows, reference=True))
    assert torch.equal(paths, decode(model, tok, [replace(r, answer="?") for r in rows], False)[1])
    cut = decode(model, tok, rows, True)[1]
    assert torch.equal(paths[:, 0], cut[:, 0])
    assert not torch.equal(paths[:, 1:], cut[:, 1:])
    result = progression(model, tok, n=3)
    for arm in result.values():
        assert len(arm["mass"]) == 4
        assert all(len(x) == 5 for x in arm["mass"])
        for case in arm["pairs"].values():
            assert 0 <= case["transition"] <= case["color"][-1] <= 3
    assert fp == _fingerprint(model)
    with pytest.raises(ValueError):
        decode(model, tok, facts(0, False), False)
