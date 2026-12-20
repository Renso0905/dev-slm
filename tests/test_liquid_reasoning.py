"""Development-only controls for autonomous depth, evidence, transfer and generation."""

import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from dev_slm_liquid.autonomy import DEPTHS, Stop, depths, policy, prefill, risk, trace
from dev_slm_liquid.binding import V418
from dev_slm_liquid.core_pilot import CorePilot, estimate
from dev_slm_liquid.model import scratch
from dev_slm_liquid.progress_v4110 import Cursor
from dev_slm_liquid.reasoning_depth import N, intervention
from dev_slm_liquid.reasoning_panels import KINDS, SUPPORTED, evidence, phrase, relation, supported
from dev_slm_liquid.reasoning_report import check_panel, pool
from dev_slm_liquid.v5_train import LIMIT


def test_compute_matched_curriculum_and_expected_cost():
    base, sweep = (depths(a, 1701) for a in ("fixed7", "range"))
    assert len(base) == len(sweep) == 56 and sum(base) == sum(sweep) == 392
    assert set(sweep) == set(range(2, 13)) and set(base) == {7}
    assert sweep == depths("range", 1701) and sweep != depths("range", 1702)
    logits = torch.zeros(1, 10, requires_grad=True)
    costs = torch.ones(1, 11, requires_grad=True)
    assert risk(logits, costs, 0).item() == pytest.approx(1)
    risk(logits, costs).backward()
    assert (logits.grad < 0).all() and costs.grad is None
    # When only depth twelve can solve the example the head should prefer to continue.
    logits.grad = None
    risk(logits, F.pad(torch.ones(1, 10), (0, 1)), 0).backward()
    assert (logits.grad > 0).all()
    assert risk(torch.full_like(logits, -100), costs, 1).item() == pytest.approx(11)
    with pytest.raises(ValueError):
        risk(logits, costs, -1)


def test_policy_stops_on_live_state_and_cache_preserves_depth():
    h = torch.zeros(1, 1, 256)
    head = policy()
    with torch.no_grad():
        head[-1].weight.zero_()
        head[-1].bias.fill_(-1)
    stop = Stop(head)
    assert not stop(2, h) and not stop(3, h) and stop(4, h)
    assert Stop(head)(12, h)
    with pytest.raises(ValueError):
        Stop(head)(2, h.expand(2, -1, -1))
    m = scratch(design=V418())
    x = torch.tensor([[20, 21, 22, 23]])
    with torch.no_grad():
        hidden, cache, d = prefill(m, x, stop_when=Stop(head), use_cache=True)
        assert d == cache.num_loops == len(cache.core_kvs) == 4
        torch.testing.assert_close(hidden, m.forward_hidden(x, num_loops=4)[0])
        assert m.forward_hidden(x[:, :1], past_cache=cache)[2] == 4
        with pytest.raises(ValueError):
            prefill(m, x[:, :1], past_cache=cache, stop_when=Stop(head))
        with pytest.raises(ValueError):
            prefill(m, x, adaptive_eps=0.1, stop_when=Stop(head))
    with pytest.raises(ValueError):
        prefill(m.train(), x, stop_when=Stop(head))


def test_trace_matches_fixed_depth_losses_and_is_causal():
    m = scratch(design=V418())
    batch = torch.tensor([[16, 17, 18, 19, 20]])
    x, y = trace(m, batch)
    assert x.shape == (4, 10, 256) and y.shape == (4, 11)
    assert not x.requires_grad and not y.requires_grad
    with torch.no_grad():
        for d in (2, 7, 12):
            hidden = m.forward_hidden(batch[:, :-1], num_loops=d)[0]
            target = F.cross_entropy(m.embedder.project_logits(hidden).transpose(1, 2), batch[:, 1:], reduction="none")[
                0
            ]
            torch.testing.assert_close(y[:, DEPTHS.index(d)], target)
    batch[:, -2:] += 10
    torch.testing.assert_close(trace(m, batch)[0][:3], x[:3])


def test_ablations_are_request_local():
    m = scratch(design=V418())
    m.cursor = Cursor("both", (3, 4, 5, 6))
    gates = m.exit_gate.clone()
    plain = intervention(m, "plain", None)
    assert not hasattr(plain.pointer, "path_gate") and hasattr(m.pointer, "path_gate")
    assert not hasattr(intervention(m, "no_cursor", None), "cursor") and m.cursor.passes == 4
    assert intervention(m, "zero_core", None).exit_gate.count_nonzero() == 0
    entry = intervention(m, "entry_only", None)
    assert torch.equal(entry.exit_gate[0], gates[0]) and not entry.exit_gate[1:].any()
    before = intervention(m, "zero_prompt", None)
    after = intervention(m, "zero_suffix", None)
    assert not before.exit_gate.any() and torch.equal(before.suffix.exit_gate, gates)
    assert not after.suffix.exit_gate.any() and torch.equal(after.exit_gate, gates)
    assert not hasattr(intervention(m, "learned_no_cursor", policy()), "cursor")
    assert torch.equal(m.exit_gate, gates)


def test_answerability_uses_only_unique_relevant_facts():
    for i in range(24):
        for kind in KINDS:
            row = evidence(i, kind)
            assert row.scope.split == "development" and len(row.records) == 6
            assert supported(row.prompt, row.records) == (kind in SUPPORTED) == (row.answer != "?")
            assert supported(row.prompt, tuple(reversed(row.records))) == (kind in SUPPORTED)
        assert evidence(i, "other_conflict").answer == evidence(i, "base").answer
    assert not supported(
        "The color for the boy is", ("The boy has the box.", "The boy has the key.", "The box is red.")
    )
    assert not supported("Unknown", ())


@pytest.mark.parametrize("kind", ["entities", "new_verbs", "diamond", "inverse", "context"])
def test_transfer_worlds_require_new_answers(kind):
    for i in range(12):
        a, b = relation(i, kind)
        assert a.prompt == b.prompt and a.answer != b.answer and a.records != b.records
        for row in (a, b):
            assert len(set(row.records)) == 6 and row.scope.split == "development"
            if kind == "inverse":
                assert f"The {row.answer} called the {row.prompt.split()[-3]}." in row.records
            elif kind == "context":
                assert row.prompt + " " + row.answer + "." in row.records
            else:
                graph = {(s.split()[1], s.split()[2]): s.split()[-1][:-1] for s in row.records}
                key, *verbs = row.prompt.split()[-(3 if kind == "diamond" else 4) :]
                for v in verbs:
                    key = graph[key, v]
                assert key == row.answer


def test_phrase_requires_combining_evidence_and_swapping_both_words():
    for i in range(12):
        a, b = (phrase(i, k) for k in ("base", "binding"))
        assert a.prompt == b.prompt
        for row in (a, b):
            color, noun = row.answer.split()
            assert row.prompt + " " + noun + "." in row.records and f"The {noun} is {color}." in row.records
            assert all(row.answer not in s for s in row.records)
        assert all(x != y for x, y in zip(a.answer.split(), b.answer.split(), strict=True))


def test_pilot_budget_parameters_and_recurrence():
    m = CorePilot().eval()
    assert estimate()["total"] == 4989662
    assert m.counts()["train_total"] == sum(p.numel() for p in m.parameters()) == 3828545
    groups = [p for group in m.parameter_groups_for_optim() for p in group]
    assert len(groups) == len(set(groups)) and set(groups) == set(m.parameters())
    with torch.no_grad():
        h, cache, d = m.forward_hidden(torch.tensor([[20, 21, 22]]), num_loops=2, use_cache=True)
        assert d == 2 and h.shape == (1, 3, 256) and cache.num_loops == 2


def test_report_rejects_impossible_hits_and_aggregates_both_splits():
    with pytest.raises(ValueError):
        check_panel("8", dict(pairs=[1, 1], first=4, depths={"8": 2 * N}))
    with pytest.raises(ValueError):
        check_panel("8", dict(pairs=[], first=4, depths={"4": 2 * N}))
    runs = json.loads(Path("reports/bi_liquid_reasoning.json").read_text())["runs"]
    assert runs["screen"]["stream"] != runs["confirm"]["stream"]
    for phase in runs.values():
        for arm in phase["arms"].values():
            rows = list(arm["seeds"].values())
            assert len(rows) == 3 and all(r["entries"] <= LIMIT for r in rows)
            assert pool(rows) == arm["summary"]
