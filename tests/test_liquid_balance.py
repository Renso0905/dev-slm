"""Independent checks for the curriculum, frozen sessions and paired probes."""

import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.balance_memory import Sessions
from dev_slm_liquid.balance_probe import PANELS, panels
from dev_slm_liquid.balance_report import check_row, compare, joint
from dev_slm_liquid.balance_train import ARMS, schedules
from dev_slm_liquid.binding import V418
from dev_slm_liquid.context_attention import Attentive
from dev_slm_liquid.context_fit import fit
from dev_slm_liquid.context_play import BATCH, WIDTH
from dev_slm_liquid.model import scratch
from dev_slm_liquid.wheel_pool import Alternative, PooledCore


class Words:
    reg_ids = [4, 5, 6, 7]
    pad_id = 0

    def __init__(self):
        self.mapping = {"\n": 11}

    def token_to_id(self, word):
        return self.mapping.setdefault(word, len(self.mapping) + 16)

    def encode(self, text):
        return [self.token_to_id(w) for w in re.findall(r"\w+|[.,]|\n", text)]


def test_no_reordering_or_loss_within_either_source():
    x = torch.arange(12 * 8 * 60).reshape(12, 8, 60)
    y, z = x + 10000, x + 20000
    result = schedules(x, z, y)
    for name, rows in result.items():
        assert rows.shape == x.shape
        if name in ("games", "stories"):
            assert torch.equal(rows, x if name == "games" else y)
        else:
            if name == "shuffled":
                assert torch.equal(rows[:, :4].flatten(), z[:6].flatten())
            else:
                assert torch.equal(rows[rows < 10000].flatten(), x[:6].flatten())
            assert torch.equal(rows[(rows >= 10000) & (rows < 20000)], y[:6].flatten())
    assert torch.equal(result["balanced"][:, 4:], result["shuffled"][:, 4:])
    assert torch.equal(result["stories_last"][:6], result["games_last"][6:])
    assert torch.equal(result["stories_last"][6:], result["games_last"][:6])
    with pytest.raises(ValueError):
        schedules(x[:5], z[:5], y[:5])


def test_live_bank_is_scoped_and_revised_once_without_weight_updates():
    parent = scratch(design=V418())
    fp = _fingerprint(parent)
    s = Sessions(parent, Words(), count=2)
    banks = [entry[0] for entry in s.rows]
    assert len({id(b) for b in banks}) == 4 and all(b.cursor == 4 for b in banks)
    assert all(
        before.correct != after.correct and before.device == after.device != stable.device
        for _, _, _, stable, before, after, _ in s.rows
    )
    with patch("dev_slm_liquid.balance_memory.free", return_value={"both": 0}) as read:
        s.measure()
        s.revise()
        s.measure()
    states = [c.args[3] for c in read.call_args_list]
    assert torch.equal(states[0], states[4]) and not torch.equal(states[2], states[6])
    assert all(x is None for x in states[1::2])
    assert all(b.cursor == 6 for b in banks)
    with pytest.raises(ValueError, match="Already"):
        s.revise()
    assert _fingerprint(parent) == fp


def test_fresh_orders_share_the_same_queries_and_evidence_across_word_changes():
    groups = panels(Words())
    assert len(groups) == 19
    assert len({r.prompt for rows in groups.values() for r in rows}) == 19 * 96

    def normalize(text):
        names = {"high": "up", "low": "down", "light": "day", "dark": "night"}
        return tuple(names.get(w, w) for w in text.split())

    for split in PANELS.values():
        for rows in zip(*(groups[k] for k in split), strict=True):
            assert len({normalize(r.prompt) for r in rows}) == len({r.answer for r in rows}) == 1
            assert len({r.prompt for r in rows}) == 4


@pytest.mark.gpu
def test_training_hook_fires_once_at_half_budget():
    parent = scratch(design=V418())
    model = Alternative(parent.requires_grad_(False), Attentive(PooledCore()))
    positions = []
    steps = 128
    current = []
    handle = model.core.register_forward_hook(lambda *args: current.append(True))
    try:
        fit(
            model.cuda(),
            torch.randint(16, 128, (steps, BATCH, WIDTH), device="cuda"),
            steps=steps,
            midpoint=lambda: positions.append(len(current)),
        )
    finally:
        handle.remove()
    assert positions == [steps // 2] and len(current) == steps


def test_joint_score_counts_each_problem_once_and_keeps_newlines_separate():
    def panel(solved, exact):
        return {"solved": solved, "exact": exact, "4": [16, 8, len(solved), len(exact), 96]}

    row = {"panels": {"a": panel([2, 4], [2]), "b": panel([4, 5], [4])}}
    assert joint(row, ("a", "b")) == {4}
    assert joint(row, ("a", "b"), "exact") == set()
    row["panels"]["a"]["exact"] = [3]
    with pytest.raises(ValueError, match="Strict"):
        joint(row, ("a", "b"))


def test_balance_summary_matches_recorded_seeds_and_applies_every_gate():
    path = Path(__file__).resolve().parents[1] / "reports" / "bi_liquid_balance.json"
    report = json.loads(path.read_text())
    assert report["positions"] == 768 * 32 * 59 and report["story_positions_per_seed"] == 16384
    assert len(set(report["held"].values())) == 2
    assert set(report["seeds"]) == {"1701", "1702", "1703"}
    runs = list(report["seeds"].values())
    assert report["results"] == {k: compare(runs, k) for k in ("prior", *ARMS)}
    for s in runs:
        assert len({s["arms"][arm]["stream"] for arm in ARMS}) == len(ARMS)
        for row in s["arms"].values():
            assert row["entries"] <= 3_000_000
            check_row(row)
    rows = [s["arms"]["balanced"] for s in runs]
    for row, s in zip(rows, runs, strict=True):
        row["language"]["audit"]["nll"] = s["arms"]["prior"]["language"]["audit"]["nll"]
        row["after"]["changed"] = 0
        row["wheels"] = {k: 0 for k in row["wheels"]}
    gates = compare(runs, "balanced")
    assert not gates["passes"] and not any(gates["gates"][k] for k in ("memory", "language", "wheels"))
