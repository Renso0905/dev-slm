"""Regression checks for the measurement code only. No external benchmark or weights."""

from dataclasses import replace

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.memory.library import Scope
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm_liquid.binding import V41
from dev_slm_liquid.buttons_v41 import twins
from dev_slm_liquid.compare_v41 import fresh
from dev_slm_liquid.model import scratch
from dev_slm_liquid.readout_trace import prepare
from dev_slm_liquid.scan import Row
from dev_slm_liquid.supplied import COLORS, ITEMS, PEOPLE
from dev_slm_liquid.supplied_eval import NEW_ITEMS, cases, generate
from dev_slm_liquid.verify_paths import evaluate, permutation, replay, worlds


@pytest.fixture(scope="module")
def tok():
    lines = [f"The {w} has the {w}. The color for the {w} is {w}.\n" for w in (*COLORS, *ITEMS, *PEOPLE, *NEW_ITEMS)]
    lines.extend(r.text() for i in range(8) for e in twins(i, "train") for r in e.history)
    lines += ["What color is the item the doctor has? The boy saw the book. The color of the item is red.\n"]
    return DevelopmentalTokenizer.train(lines * 24, vocab_size=1024, min_frequency=2)


def test_contrasts_preserve_facts_or_question():
    data = worlds(6)
    for prefix in ("competition", "fresh"):
        for a, b, c in zip(data[prefix], data[prefix + "_edit"], data[prefix + "_saw"], strict=True):
            assert a.prompt == b.prompt and a.records == c.records
            assert a.answer != b.answer == c.answer
            assert a.prompt.replace(" has", " saw") == c.prompt
            assert all(x.replace(" saw ", " has ") == y.replace(" saw ", " has ") for x, y in zip(a.records, b.records))
            if prefix == "fresh":
                assert a.prompt.startswith("What color is the item the ") and a.prompt.endswith(" has?")
                assert int(a.scope.world.split("/")[-1]) >= 2000


@torch.inference_mode()
def test_shuffle_never_crosses_boundary(tok):
    m = fresh("v41", 1701)
    mem = prepare(m, tok, cases("base", 4))[-1]
    perm = permutation(mem, 0)
    idx = torch.arange(perm.size(1)).expand_as(perm)
    assert torch.equal(perm, permutation(mem, 0)) and not torch.equal(perm, idx)
    assert torch.equal(perm.sort(1).values, idx)
    assert torch.equal(perm[~mem.evidence.valid], idx[~mem.evidence.valid])
    for group in (mem.chunk_tok_ep_idx, mem.sources.origins[..., 1]):
        assert torch.equal(group.gather(1, perm), group)


@torch.inference_mode()
def test_readout_controls_and_labels(tok):
    model = fresh("v41", 1701)
    before = _fingerprint(model)
    rows = cases("base", 4)
    pred, mass, _, gate, _ = replay(model, tok, rows, 0, reference=True)
    assert (gate == 0.5).all()
    torch.testing.assert_close(mass["learned"], mass["half"])
    assert not torch.equal(mass["learned"], mass["shuffle"])
    assert not torch.equal(mass["learned"], mass["off"])
    alt = [replace(e, answer="?") for e in rows]
    torch.testing.assert_close(pred, replay(model, tok, alt, 0)[0])
    control = scratch(seed=1701, gain=0.125, design=V41(path_copy=False))
    plain = generate(control, tok, rows)
    assert pred["off"].tolist() == [v if v is not None else -1 for v in plain]
    with pytest.raises(ValueError):
        replay(model, tok, [replace(rows[0], scope=Scope("training", "train"))], 0)
    assert before == _fingerprint(model)


@torch.inference_mode()
def test_no_span_address_leak_or_early_publication(tok):
    model = fresh("v41", 1701)
    row = next(twins(0, "train"))
    reading = row.history[0]
    ids, e = reading.encode(tok, "record")
    x = torch.tensor([ids[:-1]])
    # Hold all visible tokens fixed. Metadata cannot publish an unfinished action or correction.
    for event in (e, replace(e, correction=True, action="blue", outcome=not e.outcome, action_span=None)):
        _, cache, _ = model.forward_hidden(x, rows=(Row(row.scope, (event,)),), use_cache=True, num_loops=4)
        assert not cache.cursors[0].bank.slots and cache.cursors[0].bank.cursor == 0
    logits = []
    for event in (e, replace(e, correction=True, action="blue", outcome=not e.outcome, action_span=None)):
        logits.append(model.forward_logits(x, rows=(Row(row.scope, (event,)),), num_loops=4)[0])
    torch.testing.assert_close(*logits, rtol=0, atol=0)
    rows = cases("owner", 4)
    other = fresh("action", 1701)
    torch.testing.assert_close(replay(model, tok, rows, 0)[1], replay(other, tok, rows, 0)[1], atol=0, rtol=0)


@torch.inference_mode()
def test_small_report(tok):
    for arm in ("v4", "v41"):
        m = fresh(arm, 1701)
        result = evaluate(m, tok, 2)
        assert result["worlds"] == 2
        for mode in result["modes"].values():
            assert mode["pairs"]["competition_query"]["both"] <= mode["pairs"]["competition_query"]["valid_flips"]
        assert result["traces"]["fresh"]["entropy"] >= 0


@pytest.mark.gpu
@torch.inference_mode()
def test_batched_matches_production_cuda(tok):
    for arm in ("v4", "v41"):
        replay(fresh(arm, 1701).cuda(), tok, cases("base", 4), 0, reference=True)


@torch.inference_mode()
def test_direct_contrast_and_full_control(tok):
    from dev_slm_liquid.verify_paths import address_check, direct, direct_pairs

    a, b, c, d = direct_pairs(360)
    assert a.prompt == c.prompt and b.prompt == d.prompt and a.records == b.records
    assert a.answer == d.answer != b.answer == c.answer
    assert all(f"{r.prompt} {r.answer}." in r.records for r in (a, b, c, d))
    model = fresh("v41", 1701)
    initial = _fingerprint(model)
    assert address_check(model, tok) == dict(rows=72, max_difference=0)
    scored = direct(model, tok, 2)
    for row in scored["modes"].values():
        assert row["all_four"] <= row["query"]["both"]
    _, mass, _, _, _ = replay(model, tok, cases("base", 4), 0, exploratory=True)
    assert not torch.equal(mass["full"], mass["learned"])
    assert _fingerprint(model) == initial
