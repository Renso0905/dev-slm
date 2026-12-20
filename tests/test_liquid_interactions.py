"""Check the serialized observations and the exact counterfactuals independently."""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dev_slm_liquid.context_play import FIRST, SECOND
from dev_slm_liquid.context_probe import FAMILIES, GROUPS
from dev_slm_liquid.interaction_eval import UNSEEN, audit_rules, reorder, summarize
from dev_slm_liquid.interaction_probe import ORDERS, aggregate, edited_cell, panel, validate
from dev_slm_liquid.interaction_train import ARMS, streams, verify_streams
from dev_slm_liquid.wheels import RINGS


class Words:
    names = [word for ring in RINGS for word in ring] + ["then", "hold", "\n", *FIRST, *SECOND]

    def token_to_id(self, word):
        return 31 + self.names.index(word)

    def encode(self, text):
        return [self.token_to_id("\n" if w == "#" else w) for w in text.replace("\n", " # ").split()]


def identify(moves):
    values = {}
    for start, a, b, end, stop in moves:
        assert stop == Words().token_to_id("\n")
        assert (start - 31) // 3 == (end - 31) // 3 and start != end
        values.setdefault((a, b), set()).add((end - start) % 3)
    assert len(values) == 4
    if any(len(v) > 1 for v in values.values()):
        return "inconsistent"
    x, y, z, w = (next(iter(values[k])) for k in sorted(values))
    if x == w and y == z and x != y:
        return "agreement"
    if [x, y, z, w].count(x) in (1, 3):
        return "exception"
    assert x != w and y != z
    return "single"


def test_decode_training_plays_and_check_both_exclusions():
    with patch("dev_slm_liquid.interaction_train.STEPS", 12), patch("dev_slm_liquid.context_play.STEPS", 12):
        rows = streams(Words(), 1702)
        verify_streams(rows)
        audit_rules(Words(), rows)
        with pytest.raises(ValueError, match="rule family"):
            audit_rules(Words(), dict(rows, exception=rows["agreement"]))
        assert set(rows) == set(ARMS)
        for arm, data in rows.items():
            assert data.shape == (12, 32, 60)
            assert {identify(x) for x in data[::3].reshape(-1, 12, 5).tolist()} == {"single"}
            families = {identify(x) for x in data[1::3].reshape(-1, 12, 5).tolist()}
            if arm == "shuffled":
                assert "inconsistent" in families
            else:
                assert families == {arm} and UNSEEN.get(arm) not in families
        assert torch.equal(rows["single"], streams(Words(), 1702)["single"])
        rows["agreement"][1, 0, 3] += 1
        with pytest.raises(ValueError, match="moves"):
            verify_streams(rows)
        rows["exception"][2, 0, 0] += 1
        with pytest.raises(ValueError, match="shared"):
            verify_streams(rows)


def test_queries_follow_the_three_matching_moves_even_with_swapped_cues():
    assert validate(Words()) == 1152
    for order in ORDERS:
        for family in FAMILIES:
            rows = panel(family, order)
            for row in rows:
                start, a, b = row.prompt.split()[-3:]
                assert (a in SECOND and b in FIRST) if order == "reversed" else (a in FIRST and b in SECOND)
                target = next(w for w in RINGS if start in w)
                step = (target.index(row.answer) - target.index(start)) % 3
                src = RINGS[(RINGS.index(target) + 2) % 4]
                moves = [s.split() for s in "".join(row.records).splitlines()]
                assert [x[1:3] for x in moves].count([a, b]) == 3
                assert [(src.index(y) - src.index(x)) % 3 for x, u, v, y in moves if (u, v) == (a, b)] == [step] * 3
                if order == "blocked":
                    assert all(len({tuple(m[1:3]) for m in moves[i : i + 3]}) == 1 for i in range(0, 12, 3))


def test_one_cell_changes_both_polarities_and_the_rest_stay_fixed():
    for order in ORDERS:
        a, b = (panel(f, order) for f in ("agreement", "exception"))
        edits = Counter()
        for i in range(0, 8 * GROUPS, 8):
            cell, flip = edited_cell(a[i : i + 8], b[i : i + 8])
            edits[cell] += 1
            for j in range(8):
                x, y = a[i + j], b[i + (j ^ flip)]
                assert (x.answer != y.answer) == (j // 2 == cell)
                assert x.prompt.splitlines()[-1] == y.prompt.splitlines()[-1]
        assert edits == dict.fromkeys(range(4), 3)
        with pytest.raises(ValueError):
            edited_cell(a[:8], a[:8])


def test_joint_score_requires_the_same_groups_to_be_complete():
    def score(indices):
        pairs = [4 * i + j for i in indices for j in range(4)]
        return dict(first=2 * len(pairs), pairs=pairs, strict=pairs, terminated=96)

    row = aggregate(dict(agreement=score([0, 1]), exception=score([1, 2])))
    assert row["edits"] == 1
    assert row["panels"]["agreement"] == [16, 8, 2, 2, 96]


def test_scorecard_rebuilds_transfer_gates_and_old_skill_totals():
    report = Path(__file__).resolve().parents[1] / "reports" / "bi_liquid_interactions.json"
    study = json.loads(report.read_text())
    assert set(study["seeds"]) == {"1701", "1702", "1703"}
    assert study["positions"] == 768 * 32 * 59
    assert study["prompts"] == validate(Words())
    runs = list(study["seeds"].values())
    assert summarize(runs) == study["results"]
    for run in runs:
        assert len({run["arms"][k]["stream"] for k in ARMS}) == 4
        assert all(0 < a["entries"] <= 3_000_000 for a in run["arms"].values())
        for order in ORDERS:
            for arm, family in UNSEEN.items():
                scores = run["arms"][arm]["scores"][order]
                pairs = scores["4"]["panels"][family][1]
                assert all(0 <= n <= pairs for n in scores["reversed_pairs"].values())
                assert scores["suffix"]["panels"][family][1] == 0
                assert 0 <= scores["4"]["edits"] <= min(scores["4"]["panels"][f][2] for f in UNSEEN)


def test_swap_changes_only_the_specified_cue_words_and_is_reversible():
    ids = torch.tensor([Words().encode(r.prompt) for r in panel("agreement", "random")])
    before = ids.clone()
    for location, n in (("records", 24), ("query", 2), ("both", 26)):
        y = reorder(ids, location)
        assert torch.equal(ids, before) and ((y != ids).sum(1) == n).all()
        assert torch.equal(y[:, :60].reshape(-1, 5)[:, [0, 3, 4]], ids[:, :60].reshape(-1, 5)[:, [0, 3, 4]])
        assert torch.equal(y[:, -3], ids[:, -3])
        assert torch.equal(reorder(y, location), ids)
    assert torch.equal(reorder(reorder(ids, "records"), "query"), reorder(ids, "both"))
