"""M9 controls, transfer diagnostics and evaluation checks."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest
import torch

from dev_slm.data.binding import HEADINGS, PREFIX, TARGET, Binding, memory_spans, variants
from dev_slm.data.procedural_relations import _CANDIDATE_ENTITIES
from dev_slm.eval.binding_transfer import accumulate, prompts
from dev_slm.eval.continuation import check_binding, checked_record, sha
from dev_slm.memory import HELD_OUT_CHAIN_NODE_WORDS
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import prefix_targets

NAMES = ("otter", "falcon", "badger", "meadow", "velvet", "beaver")


def tokenizer():
    text = [" ".join(_CANDIDATE_ENTITIES)] * 24
    return DevelopmentalTokenizer.train(text, vocab_size=2048, min_frequency=2)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("hops", [1, 2])
def test_balanced_switches_and_role_control(reverse, hops):
    tok = tokenizer()
    for frame in range(len(HEADINGS)):
        group = list(variants(NAMES, list(reversed(range(2 * hops))), frame, reverse, frame % 3))
        assert len({a.prefix for a in group}) == 1
        assert sorted(Counter(a.path[-1] for a in group).values()) == [hops, hops]
        roles = []
        bound = []
        for account in group:
            assert not any(s in account.text + account.prefix for s in ("?", "TASK:", "ARRAY:", "ANSWER:"))
            edges = [(s.split()[0], s.rstrip(".").split()[-1]) for s in account.facts]
            follow = {b: a for a, b in edges} if reverse else dict(edges)
            path = [NAMES[0]]
            for _ in range(hops):
                path.append(follow[path[-1]])
            assert tuple(path) == account.path and account.text.startswith(path[-1] + ".")
            roles.append(memory_spans(account, tok.encode, "roles", 256))
            bound.append(memory_spans(account, tok.encode, "bound", 256))
            assert Counter(sum(roles[-1], ())) == Counter(sum(bound[-1], ()))
        assert all(row == roles[0] for row in roles)
        assert len(set(map(tuple, bound))) == len(group)
        for i, example in enumerate(group):
            for bit in range(hops):
                assert example.path[-1] != group[i ^ (1 << bit)].path[-1]


def test_matched_batches_no_lookahead_and_audit():
    tok = tokenizer()
    records = {}
    for mode in ("bound", "roles"):
        c = Binding([4] * 4, 1701, mode, tok, banned=HELD_OUT_CHAIN_NODE_WORDS | {"otter"})
        assert not set(c.names).intersection(HELD_OUT_CHAIN_NODE_WORDS | {"otter"})
        assert c.plan == {2, 3}
        for step in sorted(c.plan):
            w, memory = c.batch(step, tok, 384, 256)
            assert w.shape == (16, PREFIX + TARGET)
            inputs, labels, mask = prefix_targets(torch.as_tensor(w), tok.reg_ids, PREFIX)
            assert inputs[0, -TARGET] == tok.reg_ids[-1]
            np.testing.assert_array_equal(labels.numpy(), w[:, PREFIX:])
            assert not mask[:PREFIX, PREFIX:].any()
            assert memory.target_pos_ep_idx is None
            assert memory.chunk_tok_valid.any(-1).all()
        cfg = dict(total_steps=4, target=384, batch_size=1)
        records[mode] = dict(training=dict(config=cfg, curriculum=c.audit()))
    check_binding(records)
    control = records["roles"]["training"]["curriculum"]
    control["exposure_sha256"] = "different"
    with pytest.raises(ValueError, match="exposure"):
        check_binding(records)
    control["packing_sha256"] = records["bound"]["training"]["curriculum"]["packing_sha256"]
    with pytest.raises(ValueError, match="unpaired"):
        check_binding(records)


def test_rejects_unsafe_truncated_or_incomplete_training(monkeypatch):
    tok = tokenizer()
    c = Binding([4] * 4, 11, "bound", tok, banned=HELD_OUT_CHAIN_NODE_WORDS)
    with pytest.raises(ValueError, match="budget"):
        c.batch(2, tok, 384, 1)
    with pytest.raises(ValueError, match="complete groups"):
        c.batch(2, tok, TARGET, 256)
    monkeypatch.setattr(c.filter, "is_safe_document", lambda _: False)
    with pytest.raises(ValueError, match="Unsafe"):
        c.batch(2, tok, 384, 256)


def test_swap_diagnostic_requires_correct_responses_on_both_sides():
    counts = Counter()
    accumulate(counts, [1, 0, 0, 1])  # fixed first option regardless of the links
    assert counts["correct"] == 2 and counts["changed"] == counts["both_correct"] == 0
    accumulate(counts, [0, 0])  # changed in the wrong direction
    assert counts["changed"] == 1 and counts["both_correct"] == 0
    accumulate(counts, [1, 1, 1, 1])
    assert counts["all_correct"] == 1 and counts["both_correct"] == 4 and counts["swaps"] == 9
    for direction in ("before", "after"):
        forms = list(prompts("opaque", direction))
        assert len(forms) == 3 and all("opaque" in prompt for _, prompt, _ in forms)
        assert forms[-1][1] == f"Question: Which comes {direction} opaque?\nAnswer:"


def test_reused_logs_must_match_weights_and_keys(tmp_path):
    checkpoint = tmp_path / "checkpoint_final.pt"
    keys = tmp_path / "episodic_keys.npz"
    checkpoint.write_bytes(b"model")
    keys.write_bytes(b"keys")
    log = tmp_path / "log.json"
    rows = [dict(trial=i) for i in range(1452)]
    data = dict(run=tmp_path.name, checkpoint=sha(checkpoint), dense_keys=sha(keys), rows=rows)
    log.write_text(json.dumps(data))
    assert checked_record(log, tmp_path) == data
    log.write_text(json.dumps(dict(data, rows=rows[:-1] + rows[:1])))
    with pytest.raises(ValueError, match="duplicated"):
        checked_record(log, tmp_path)
    log.write_text(json.dumps(data))
    keys.write_bytes(b"other")
    with pytest.raises(ValueError, match="key"):
        checked_record(log, tmp_path)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint"):
        checked_record(log, tmp_path)
