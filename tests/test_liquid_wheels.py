"""Guards for forward-only play, held-out transfer and neural attribution."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dev_slm_liquid.binding import V418
from dev_slm_liquid.model import scratch
from dev_slm_liquid.wheel_eval import adapted, adjacent, predict, without_updates
from dev_slm_liquid.wheel_patch import Interchange, exchange, original_interventions, swap_summary
from dev_slm_liquid.wheel_pool import Alternative, PooledCore
from dev_slm_liquid.wheel_probe import PANELS, SPLITS, N, measure, panel
from dev_slm_liquid.wheel_report import compact, compare, decision
from dev_slm_liquid.wheel_stress import mixed, summarize
from dev_slm_liquid.wheel_train import check_reader, outside
from dev_slm_liquid.wheels import BATCH, BEATS, RINGS, episodes, stream, symbols


class Words:
    ids = {w: i + 16 for i, w in enumerate([w for ring in RINGS for w in ring] + ["then", "hold", "\n"])}

    def encode(self, s):
        return [self.ids[s if s == "\n" else s.strip()]]


def test_paired_stream_preserves_every_observation_at_each_position():
    tok = Words()
    plays = episodes(tok, 1701, 4)
    rings, moves, end = symbols(tok)
    shared, null = (v.view(4, BATCH // 2, 2, BEATS, 4) for v in plays.values())
    assert torch.equal(shared.sort(dim=2).values, null.sort(dim=2).values)
    assert torch.equal(shared[..., :2], null[..., :2]) and not torch.equal(shared, null)
    assert torch.equal(shared, episodes(tok, 1701, 4)["shared"].view_as(shared))
    assert (shared[..., 3] == end).all()
    for row in shared.reshape(-1, BEATS, 4).tolist():
        seen = set()
        for x, action, y, _ in row:
            which = next(i for i, r in enumerate(rings) if x in r)
            assert y in rings[which] and action in moves and (x == y) == (action == moves[1])
            seen.add(which)
        assert all((i + 2) % 4 not in seen for i in seen)


@pytest.mark.parametrize("kind", PANELS)
def test_held_out_wheels_are_balanced_unseen_and_identifiable(kind):
    seen = set()
    for split in (*SPLITS, "audit"):
        rows = panel(kind, split)
        assert len(rows) == 2 * N
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a.answer != b.answer and a.prompt.split()[-2:] == b.prompt.split()[-2:]
            assert Counter(a.prompt.split()) == Counter(b.prompt.split())
            if kind == "delay":
                assert a.records[-3:] == b.records[-3:]
            for row in (a, b):
                assert row.prompt not in seen
                seen.add(row.prompt)
                assert len(row.records) == 6 and row.prompt.startswith("".join(row.records))
                assert not {a.answer, b.answer}.intersection(row.prompt.split())
                j = next(i for i, r in enumerate(RINGS) if row.prompt.split()[0] in r)
                source, target = RINGS[j], RINGS[(j + 2) % 4]
                signs = []
                for observation in "".join(row.records).splitlines():
                    x, cue, y = observation.split()
                    if cue == "hold":
                        assert x == y
                    else:
                        signs.append((source.index(y) - source.index(x)) % 3)
                assert sorted(Counter(signs).values()) == {"clean": [6], "delay": [3], "majority": [3, 6]}[kind]
                step = Counter(signs).most_common(1)[0][0]
                assert row.answer == target[(target.index(row.prompt.split()[-2]) + step) % 3]
                assert adjacent([row])[0].answer in RINGS[(j + 1) % 4]


def test_first_token_requires_both_directions_and_strict_needs_both_newlines():
    tok = Words()
    rows = panel("clean", "screen")
    answers = [tok.encode(r.answer)[0] for r in rows]
    ends = [True] * len(rows)
    ends[0] = False
    assert compact(measure(rows, answers, ends, tok)) == dict(first=2 * N, pairs=N, strict=N - 1, terminated=2 * N - 1)
    answers[1::2] = answers[::2]
    assert not measure(rows, answers, ends, tok)["pairs"]
    with pytest.raises(ValueError):
        compact(dict(first=2 * N, pairs=[], strict=[], terminated=0))


def test_original_core_only_checkpoint_and_reader_isolation(tmp_path):
    model = scratch(design=V418())
    path = tmp_path / "block.pt"
    weights = model.core.state_dict()
    weights["wq.weight"] = weights["wq.weight"] + 1
    torch.save(weights, path)
    other = adapted(model, path)
    assert other.core is not model.core and other.cell is model.cell and outside(model) == outside(other)
    assert not torch.equal(other.core.wq.weight, model.core.wq.weight)
    assert not without_updates(other).exit_gate.any() and other.exit_gate.any()
    with (
        patch.object(other.cell.binding, "step", side_effect=AssertionError),
        patch.object(other.pointer, "choose", side_effect=AssertionError),
    ):
        logits, words, ends = predict(other, torch.tensor([[17, 19, 20, 23]]), 2)
        assert logits.shape == (1, 8192) and words.item() == logits.argmax().item() and ends.shape == (1,)


def test_summary_is_causal_and_the_only_trainable_module_is_the_alternative_core():
    m = scratch(design=V418()).requires_grad_(False)
    block = PooledCore()
    assert sum(p.numel() for p in block.parameters()) == 420640
    candidate = Alternative(m, block).eval()
    assert {p for p in candidate.parameters() if p.requires_grad} == set(block.parameters())
    x = torch.arange(16, 32).view(2, 8)
    h = candidate.forward_hidden(x, num_loops=4)[0]
    changed = x.clone()
    changed[:, 5:] += 7
    torch.testing.assert_close(h[:, :5], candidate.forward_hidden(changed, num_loops=4)[0][:, :5])
    h[:, -1, 0].sum().backward()
    assert block.write.weight.grad.abs().sum() > 0 and all(p.grad is None for p in m.parameters())
    before = exchange(h)
    torch.testing.assert_close(exchange(before), h)
    assert torch.equal(before[:, -2:], h[:, -2:]) and torch.equal(before[0, :-2], h[1, :-2])


def test_gate_checks_all_seeds_and_strongest_control():
    assert decision([100, 100, 100], [[20, 30, 40], [90, 70, 90]])["passes"]
    assert not decision([100, 100, 100], [[101, 20, 20]])["passes"]
    assert not decision([100, 100, 100], [[95, 98, 99]])["passes"]
    with pytest.raises(ValueError):
        decision([100, 100], [[1, 2]])


def test_published_comparison_uses_matched_arms():
    study = json.loads(Path("reports/bi_liquid_wheels.json").read_text())
    runs = list(study["seeds"].values())
    assert len(runs) == 3 and study["short_tokens"] == 1015808
    for label, prefix in (("original", ""), ("pooled", "pool_"), ("extended", "long_"), ("long_original", "base_")):
        for split, summary in study["results"][label].items():
            assert compare(runs, prefix, split) == summary
        for row in runs:
            assert row["arms"][prefix + "shared"]["fit"]["entries"] <= 3000000
    for row in runs:
        for arm in ("shared", "independent"):
            a, b = (row["arms"][prefix + arm]["fit"] for prefix in ("base_", "long_"))
            assert a["stream"] == b["stream"] and len(a["loss_by_64"]) == len(b["loss_by_64"]) == 24
        for recipe, key in (("original", "base_shared"), ("pooled", "long_shared")):
            for kind in PANELS:
                patch_result = row["patch"][recipe][kind]
                n = row["arms"][key]["panels"]["audit_" + kind]["4"]["pairs"]
                assert n == len(patch_result["normal"])
                assert sum(patch_result["core"].values()) <= n
                assert sum(patch_result["prelude"].values()) <= n


def test_three_sources_rotate_the_exception_with_identical_query_and_word_counts():
    panels = [mixed(j) for j in range(3)]
    for i in range(N):
        group = [row for p in panels for row in p[2 * i : 2 * i + 2]]
        assert len({r.prompt for r in group}) == 6
        assert len({tuple(r.prompt.split()[-2:]) for r in group}) == 1
        assert all(Counter(r.prompt.split()) == Counter(group[0].prompt.split()) for r in group)
        for row in group:
            votes = []
            for line in "".join(row.records).splitlines():
                x, _, y = line.split()
                wheel = next(r for r in RINGS if x in r)
                votes.append((wheel.index(y) - wheel.index(x)) % 3)
            assert sorted(Counter(votes).values()) == [3, 6]
            word = row.prompt.split()[-2]
            target = next(r for r in RINGS if word in r)
            assert row.answer == target[(target.index(word) + Counter(votes).most_common(1)[0][0]) % 3]
    result = summarize([dict(pairs=[0, 1], strict=[0]), dict(pairs=[0, 2], strict=[0]), dict(pairs=[0, 1], strict=[])])
    assert result == dict(pairs=6, groups=1, strict=0)


def test_extended_budget_preserves_prefix_and_requires_reader_controls(tmp_path):
    with patch("dev_slm_liquid.wheels.episodes", side_effect=[{"x": torch.tensor([3])}, {"x": torch.tensor([4, 5])}]):
        assert stream(None, 1701, True)["x"].tolist() == [3, 4, 5]
    for label, n in (("reader", 6), ("audit", 3)):
        gate = dict(initial="start", results={j: {"zero_prompt": {"pairs": []}} for j in range(n)})
        file = tmp_path / f"1701.{label}.json"
        file.write_text(json.dumps(gate))
    check_reader(tmp_path, 1701, "start", True)
    gate["results"][0]["zero_prompt"]["pairs"] = [0]
    file.write_text(json.dumps(gate))
    with pytest.raises(ValueError):
        check_reader(tmp_path, 1701, "start", True)
    with pytest.raises(ValueError):
        check_reader(tmp_path, 1701, "wrong", False)


def test_summary_exchange_is_scoped_even_after_an_exception():
    block = PooledCore().eval()
    x = torch.randn(2, 7, 256)
    with torch.no_grad():
        normal = block(x, 4)
        flipped = swap_summary(block, x)
        assert not torch.equal(normal, flipped)
        torch.testing.assert_close(normal, block(x, 4))
        with pytest.raises(RuntimeError):
            swap_summary(block, x[:1])
        torch.testing.assert_close(normal, block(x, 4))


def test_interchange_preserves_query_and_exchanges_prelude_sensory_values():
    model = scratch(design=V418())
    ids = torch.tensor([[21, 22, 23, 24, 25], [26, 27, 28, 24, 25]])
    x = model.embedder.embed(ids)
    with torch.inference_mode():
        h, v0, *_ = model.prelude.forward_cached(x, model.rope, return_v0=True)
        altered, values, *_ = Interchange(model.prelude, False).forward_cached(x, model.rope, return_v0=True)
        torch.testing.assert_close(altered, exchange(h))
        torch.testing.assert_close(values[:, :, :-2], v0.flip(0)[:, :, :-2])
        torch.testing.assert_close(values[:, :, -2:], v0[:, :, -2:])
        results = original_interventions(model, ids)
        assert set(results) == {"normal", "prelude", "core"}
        assert torch.equal(predict(model, ids, 4)[1], results["normal"])
