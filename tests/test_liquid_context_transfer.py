"""Counterfactual integrity, context attention, replay, depth and bank isolation."""

import json
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.autonomy import Stop, policy, prefill
from dev_slm_liquid.binding import V418
from dev_slm_liquid.context_attention import LONG, Attentive, summarize
from dev_slm_liquid.context_eval import bank_view
from dev_slm_liquid.context_play import FIRST, SECOND, extended_stream, plays
from dev_slm_liquid.context_probe import ALL_SPLITS, FAMILIES, cases, grade, rule, validate
from dev_slm_liquid.context_report import MODES_ALL, PRIMARY, diagnostics, eligible, pack, summary
from dev_slm_liquid.context_stop import exits, pool_trace, replay
from dev_slm_liquid.context_trace import exchange_writes, intervention, sites
from dev_slm_liquid.model import scratch
from dev_slm_liquid.wheel_eval import predict
from dev_slm_liquid.wheel_pool import Alternative, PooledCore
from dev_slm_liquid.wheels import RINGS


class Words:
    names = [x for ring in RINGS for x in ring] + ["then", "hold", "\n", *FIRST, *SECOND]

    def token_to_id(self, word):
        return 16 + self.names.index(word)

    def encode(self, text):
        return [self.token_to_id("\n" if s == "#" else s) for s in text.replace("\n", " # ").split()]


def test_stream_contains_only_forward_single_cue_rules_and_preserves_each_position():
    samples = plays(Words(), 1701, 3)
    main, control = (x.view(-1, 2, 12, 5) for x in samples.values())
    assert torch.equal(main.sort(dim=1).values, control.sort(dim=1).values)
    assert torch.equal(main[..., :3], control[..., :3]) and not torch.equal(main, control)
    assert torch.equal(samples["coherent"], plays(Words(), 1701, 3)["coherent"])
    encountered = set()
    for row in main.view(-1, 12, 5).tolist():
        mapping = {}
        wheels = set()
        for x, a, b, y, stop in row:
            assert stop == Words().token_to_id("\n")
            w = (x - 16) // 3
            assert w == (y - 16) // 3 and x != y
            wheels.add(w)
            mapping.setdefault((a, b), set()).add((y - x) % 3)
        assert len(wheels) == 2 and all((i + 2) % 4 not in wheels for i in wheels)
        assert len(mapping) == 4 and all(len(s) == 1 for s in mapping.values())
        table = tuple(next(iter(mapping[k])) - 1 for k in sorted(mapping))
        encountered.add(table)
    assert encountered == {(0, 0, 1, 1), (1, 1, 0, 0), (0, 1, 0, 1), (1, 0, 1, 0)}


def test_equal_budget_rehearsal_and_shuffled_controls():
    with patch("dev_slm_liquid.context_play.STEPS", 4), patch("dev_slm_liquid.context_play.BATCH", 6):
        x, y, z = [
            extended_stream(Words(), 1701, review=r, shuffle=s)
            for r, s in ((True, False), (False, False), (True, True))
        ]
        assert x.shape == y.shape == z.shape == (12, 6, 60)
        for k in (0, 1):
            assert torch.equal(x[k::3], y[k::3])
            assert not torch.equal(x[k::3], z[k::3])
        assert torch.equal(x[2::3], z[2::3]) and not torch.equal(x[2::3], y[2::3])


def test_balanced_absent_targets_and_four_queries_per_world():
    tok = Words()
    assert validate(tok) == 1536
    for split in ALL_SPLITS:
        for kind in FAMILIES:
            rows = cases(kind, split)
            for start in range(0, len(rows), 8):
                for side in (0, 1):
                    questions = rows[start + side : start + 8 : 2]
                    assert len({r.records for r in questions}) == 1
                    assert len({r.prompt.split()[-3] for r in questions}) == 1
                    assert len({tuple(r.prompt.split()[-2:]) for r in questions}) == 4
                    for row in questions:
                        x, u, v = row.prompt.split()[-3:]
                        target = next(r for r in RINGS if x in r)
                        query = (target.index(row.answer) - target.index(x)) % 3
                        evidence = []
                        for line in "".join(row.records).splitlines():
                            a, b, c, d = line.split()
                            source = next(r for r in RINGS if a in r)
                            assert (RINGS.index(source) + 2) % 4 == RINGS.index(target)
                            if (b, c) == (u, v):
                                evidence.append((source.index(d) - source.index(a)) % 3)
                        assert evidence == [query] * 3
    for i in range(4):
        for kind in ("agreement", "exception"):
            y = rule(kind, i)
            assert y[:2] != y[2:] and y[::2] != y[1::2]


def test_grading_disallows_partial_tables_and_early_stops():
    tok = Words()
    rows = cases("agreement", "audit")
    words = torch.tensor([tok.encode(r.answer)[0] for r in rows])
    last = torch.full_like(words, tok.token_to_id("\n"))
    words[0] = words[1]
    last[12] = 0
    assert pack(grade(tok, rows, words, last)) == [95, 47, 11, 10, 95]
    with pytest.raises(ValueError):
        pack(dict(first=96, pairs=48, complete=3, strict=2, terminated=96))
    assert eligible([2, 2, 2], [[0, 0, 0], [1, 0, 0]])
    assert not eligible([8, 9, 0], [[0, 0, 1]])


def test_attention_is_causal_and_uniform_limit_is_exact():
    x = torch.randn(2, 13, 192)
    writes = torch.randn(2, 13, 1)
    projection = nn.Linear(192, 32, bias=False)
    baseline = summarize(x, writes, projection)
    future = x.clone()
    future[:, 7:] *= -7
    w = writes.clone()
    w[:, 7:] += 15
    torch.testing.assert_close(summarize(future, w, projection)[:, :7], baseline[:, :7])
    with torch.no_grad():
        projection.weight.zero_()
        expected = (writes.cumsum(1) / torch.arange(1, 14).view(1, -1, 1).sqrt()).tanh()
        torch.testing.assert_close(summarize(x, writes, projection), expected)
    block = Attentive(PooledCore())
    h = torch.randn(2, 10, 256)
    torch.testing.assert_close(block(h, 4, True), block.base(h, 4))
    block(h, 4)[0, 6, 1].backward()
    assert block.match.weight.grad.abs().sum() > 0


def test_interchange_changes_only_matched_positions_and_leaves_no_hook():
    rows = cases("exception", "final")[:8]
    ids = torch.tensor([Words().encode(r.prompt) for r in rows])
    a, b = (sites(ids, m) for m in (True, False))
    assert not (a & b).any() and (a.sum(1) == 3).all() and (b.sum(1) == 3).all()
    assert not a[:, -3:].any() and not b[:, -3:].any()
    x = torch.randn(*ids.shape, 1)
    altered = exchange_writes(x, a)
    torch.testing.assert_close(altered[~a], x[~a])
    torch.testing.assert_close(altered[::2][a[::2]], x[1::2][a[1::2]])
    model = Alternative(scratch(design=V418()), Attentive(PooledCore())).eval()
    with torch.inference_mode():
        before = intervention(model, ids)
        intervention(model, ids, a)
        assert torch.equal(before, intervention(model, ids))


def test_protected_path_reuses_outer_weights_without_switching_the_active_model():
    model = scratch(design=V418())
    other = copy(model)
    other._modules = model._modules.copy()
    other.core = deepcopy(model.core)
    with torch.no_grad():
        other.core.wq.weight.add_(1)
    fp = _fingerprint(other)
    protected = bank_view(other, model)
    assert protected.core is model.core and protected.cell is other.cell
    assert _fingerprint(protected) == _fingerprint(model) != fp == _fingerprint(other)
    other.final_norm = deepcopy(model.final_norm)
    with torch.no_grad():
        other.final_norm.weight.add_(1)
    with pytest.raises(ValueError):
        bank_view(other, model)


def test_batched_stopping_matches_fresh_single_request_cache():
    model = scratch(design=V418())
    head = policy().eval()
    with torch.no_grad():
        head[-1].weight.zero_()
        head[-1].bias.fill_(-1.0)
    ids = torch.tensor([[20, 21, 22, 23], [30, 17, 39, 41]])
    assert exits(model, head, ids).tolist() == [4, 4]
    first, ends, hist = replay(model, head, ids)
    assert hist == {4: 2}
    for i, x in enumerate(ids.split(1)):
        _, cache, d = prefill(model, x, stop_when=Stop(head), use_cache=True)
        assert cache.num_loops == d == 4
        _, answer, last = predict(model, x, d)
        assert first[i] == answer[0] and ends[i] == last[0]
    with torch.no_grad():
        head[-1].bias.fill_(-30.0)
    assert exits(model, head, ids).tolist() == [12, 12]


def test_attention_exit_losses_match_actual_causal_decodes():
    model = Alternative(scratch(design=V418()), Attentive(PooledCore())).eval()
    ids = torch.tensor([[18, 19, 20, 21, 22, 23]])
    x, y = pool_trace(model, ids)
    assert x.shape == (5, 10, 256) and y.shape == (5, 11)
    assert not x.requires_grad and not y.requires_grad
    with torch.no_grad():
        for depth in (2, 4, 12):
            h = model.forward_hidden(ids[:, :-1], num_loops=depth)[0]
            logits = model.embedder.project_logits(h)
            direct = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
            torch.testing.assert_close(y[:, depth - 2], direct[0])
        head = policy().eval()
        head[-1].weight.zero_()
        head[-1].bias.fill_(-1)
        words, ends, hist = replay(model, head, ids)
        _, first, last = predict(model, ids, 4)
        assert hist == {4: 1} and torch.equal(first, words) and torch.equal(last, ends)


def test_context_scorecard_reproduces_all_control_comparisons_and_diagnostics():
    path = Path(__file__).resolve().parents[1] / "reports" / "bi_liquid_context_transfer.json"
    study = json.loads(path.read_text())
    runs = list(study["seeds"].values())
    assert set(study["seeds"]) == {"1701", "1702", "1703"}
    assert study["prompts"] == validate(Words())
    assert study["positions"] == 768 * 32 * 59
    assert study["long_positions"] == 3 * study["positions"]
    assert study["calibration_positions"] == 12 * 32 * 59
    for run in runs:
        assert set(run["arms"]) == set(MODES_ALL)
        assert all(0 < a["entries"] <= 3_000_000 for a in run["arms"].values())
        assert all(p[m][1] == 0 for p in run["reader"].values() for m in ("8", "zero_prompt"))
    assert study["results"] == {
        name: {
            split: {family: summary(runs, name, split, family) for family in FAMILIES}
            for split in (ALL_SPLITS if name in LONG else ALL_SPLITS[:-1])
        }
        for name in PRIMARY
    }
    assert study["final_diagnostics"] == {
        name: diagnostics(runs, name, "final" if name in LONG else "audit") for name in MODES_ALL
    }
