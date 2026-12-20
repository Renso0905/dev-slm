"""Consolidation, training-only latent loss and reproducible v4.9 controls."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.binding import V418
from dev_slm_liquid.bundle_v49 import ENTRIES, REGISTERS, count, load_bundle, save_bundle
from dev_slm_liquid.model import scratch
from dev_slm_liquid.nextlat_v49 import NextLat, losses, windows
from dev_slm_liquid.progress_v4110 import Cursor
from dev_slm_liquid.relations_v419 import PredicateReader
from dev_slm_liquid.score_v49 import START, fork
from dev_slm_liquid.semantics import StoryVectors


def fixture():
    m = scratch("BACA", seed=1701, gain=0.125, design=V418())
    walk = m.cell.binding.walk
    keys = torch.zeros(8080, 4, dtype=torch.long)
    keys[:, -1] = torch.arange(1, 8081)
    walk.stories = StoryVectors(keys, torch.zeros(8080, 48))
    walk.predicates = PredicateReader(
        torch.arange(1, 2342), torch.arange(2341) % 788 + 1, torch.zeros(788, 48), torch.zeros(8192, dtype=torch.bool)
    )
    m.cursor = Cursor("both", REGISTERS)
    return m.eval()


def test_v49_bundle_is_standalone_and_checks_behavior(tmp_path):
    m = fixture()
    fp = _fingerprint(m)
    dest = tmp_path / "v49.pt"
    assert save_bundle(m, dest, arm="v49", parent=fp) == fp
    model = load_bundle(dest)
    assert model.cursor == m.cursor and _fingerprint(model) == fp and count(model) == ENTRIES
    with pytest.raises(FileExistsError):
        save_bundle(m, dest, arm="v49", parent=fp)
    with pytest.raises(ValueError):
        load_bundle(dest, arm="nextlat")
    data = torch.load(dest, weights_only=True)
    for changes in (
        dict(cursor="count"),
        dict(entries=ENTRIES + 1),
        dict(registers=(1, 2, 3, 4)),
        dict(parent="wrong"),
    ):
        torch.save({**data, **changes}, tmp_path / "bad.pt")
        with pytest.raises(ValueError):
            load_bundle(tmp_path / "bad.pt")
    data["weights"]["cell.binding.walk.stories.vectors"][0, 0] = 1
    torch.save(data, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="drift"):
        load_bundle(tmp_path / "bad.pt")
    m.cursor = replace(m.cursor, arm="ordered")
    with pytest.raises(ValueError):
        save_bundle(m, tmp_path / "other.pt", arm="v49", parent=fp)


def test_latent_alignment_detach_and_mask():
    head = NextLat()
    assert sum(p.numel() for p in head.parameters()) == 36_864
    h = torch.randn(1, 4, 256, requires_grad=True)
    e = torch.randn(1, 3, 64, requires_grad=True)
    valid = torch.tensor([[False, True, False]])
    value = head(h, e, valid)
    expected = torch.nn.functional.smooth_l1_loss(head.predict(torch.cat((h[:, 1], e[:, 1]), -1)), h[:, 2])
    torch.testing.assert_close(value, expected)
    value.backward()
    assert e.grad is None and h.grad[:, 1].norm() > 0 and h.grad[:, [0, 2, 3]].count_nonzero() == 0
    assert all(p.grad.norm() > 0 for p in head.parameters())
    assert head(h, e, ~torch.ones_like(valid)) == 0
    with pytest.raises(ValueError):
        head(h, e, valid[:, 1:])


def check_causal(device, tmp_path):
    m = fixture().to(device)
    fp = _fingerprint(m)
    head = NextLat().to(device)
    rows = torch.arange(40, 52, device=device).view(1, -1)
    ce, _ = losses(m, rows)
    with_head, aux = losses(m, rows, head)
    torch.testing.assert_close(ce, with_head)
    changed = rows.clone()
    changed[:, -1] += 9
    other, other_aux = losses(m, changed, head)
    torch.testing.assert_close(aux, other_aux)
    torch.testing.assert_close(other[:, :-1], ce[:, :-1])
    changed[:, 6:] += 7
    torch.testing.assert_close(
        m.forward_hidden(rows, num_loops=4)[0][:, :6], m.forward_hidden(changed, num_loops=4)[0][:, :6]
    )
    aux.backward()
    assert m.embedder.emb.weight.grad.norm() > 0
    # Simulate an update and verify that neither the head nor its inputs are exported.
    with torch.no_grad():
        m.embedder.emb.weight[40, 0] += 0.01
    dest = tmp_path / "nextlat.pt"
    save_bundle(m, dest, arm="nextlat", parent=fp)
    with pytest.raises(ValueError):
        load_bundle(dest)
    restored = load_bundle(dest, arm="nextlat", parent=fp)
    assert _fingerprint(restored) == _fingerprint(m)
    assert not any(isinstance(module, NextLat) for module in restored.modules())
    assert count(restored) == ENTRIES


def test_causal_nextlat_and_export(tmp_path):
    check_causal("cpu", tmp_path)


@pytest.mark.gpu
def test_cuda_nextlat_and_export(tmp_path):
    check_causal("cuda", tmp_path)


def test_no_cross_document_or_duplicate_windows():
    class Tok:
        def encode_word(self, word):
            return (int(word),)

    words = ["20", "21", "22", "23"]
    ids = np.array([0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3])
    lengths = np.array([2, 3, 3, 3, 1])
    train, test = windows(words, ids, lengths, Tok(), 1, 1, 2)
    assert train.tolist() == [[21] * 3] and test.tolist() == [[22] * 3]
    with pytest.raises(ValueError):
        windows(words, ids, lengths, Tok(), 2, 1, 2)


def test_fresh_fork_changes_only_order():
    for i in range(START, START + 40):
        a, b = fork(i)
        assert a.records == b.records and a.answer != b.answer
        assert Counter(a.prompt.split()) == Counter(b.prompt.split())
        links = {(r.split()[1], r.split()[2]): r.split()[-1][:-1] for r in a.records}
        for row in (a, b):
            src, *verbs = row.prompt.split(" the ")[-1].split()
            for verb in verbs:
                src = links[src, verb]
            assert src == row.answer and row.scope.split == "development"


def test_crossed_probe_controls_and_ends():
    from dev_slm_liquid.joint_v49 import crossed

    for depth in (1, 3):
        literal = list(crossed(32000, "sees", depth))
        changed = list(crossed(32000, "observes", depth))
        assert literal[0].answer != literal[1].answer
        for left, right in zip(literal, changed, strict=True):
            assert left.records == right.records and left.answer == right.answer
            assert left.prompt.replace(" sees", " observes") == right.prompt
            src, *words = left.prompt.split(" the ")[-1].split()
            links = {(s.split()[1], s.split()[2]): s.split()[-1][:-1] for s in left.records}
            for verb in words:
                src = links[src, verb]
            assert src == left.answer


def test_paired_language_weights_and_word_boundaries():
    from dev_slm_liquid.language_v49 import paired_delta, verb_mask

    flags = torch.zeros(8192, dtype=torch.bool)
    flags[28] = True
    reader = PredicateReader(torch.tensor([20, 21 * 8192 + 28]), torch.tensor([1, 2]), torch.eye(2, 48), flags)
    rows = torch.tensor([[20, 21, 28, 23, 20, 28, 23]])
    mask = verb_mask(rows, reader)
    assert mask.tolist() == [[True, False, True, False, False, False]]
    result = paired_delta(torch.ones(3, 1, 6), mask)
    assert result["interval95"] == [1, 1] and result["tokens_per_seed"] == 2
    with pytest.raises(ValueError):
        paired_delta(torch.ones(3, 1, 6), ~torch.ones_like(mask))


def test_matched_budget_guard():
    from dev_slm_liquid.nextlat_v49 import BATCH, HOLDOUT, STEPS, WIDTH
    from dev_slm_liquid.report_v49 import check_language

    trained = dict(stream="abc", targets=BATCH * WIDTH * STEPS, steps=STEPS, aux_params=36_864)
    paired = dict(holdout="test", stream="abc")
    item = dict(
        seed=1701,
        arm="nextlat",
        initial="parent",
        fingerprint="new",
        holdout="test",
        evaluation=dict(tokens=HOLDOUT * WIDTH),
        training=trained,
    )
    args = (1701, "nextlat", "parent", "new", paired)
    check_language(item, *args)
    for bad in (dict(targets=10), dict(aux_params=0), dict(stream="abc2"), dict(steps=1)):
        with pytest.raises(ValueError):
            check_language({**item, "training": {**trained, **bad}}, *args)


@torch.inference_mode()
def test_public_reader_is_frozen_and_rejects_oversized_inputs():
    from dev_slm_liquid.public_v49 import respond

    class Tok:
        reg_ids = REGISTERS
        eos_id = 2
        pad_id = 0

        def encode(self, text):
            return [int(t) for t in text.split()]

        def token_to_id(self, token):
            return 7

        def decode(self, tokens, **kwargs):
            assert len(tokens) <= 16
            return " ".join(map(str, tokens))

    tok = Tok()
    model = fixture()
    fp = _fingerprint(model)
    records = ("70 20 30 35 21 71", "70 21 30 35 22 71")
    first = respond(model, tok, "80 20 30 30", records)
    assert isinstance(respond(model, tok, "80 20", ()), str)
    assert first == respond(model, tok, "80 20 30 30", records)
    assert _fingerprint(model) == fp
    for prompt, pages in (("20 " * 1005, records), ("20", ("21 " * 97,)), ("", records)):
        with pytest.raises(ValueError, match="Invalid public"):
            respond(model, tok, prompt, pages)
