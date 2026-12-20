"""Check matched games and held-out surface forms without a model checkpoint."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from dev_slm_liquid.context_play import FIRST, SECOND
from dev_slm_liquid.format_audit import canonical, verify
from dev_slm_liquid.format_eval import combine, overlap
from dev_slm_liquid.format_probe import FORMATS, LEXICONS, trials, validate
from dev_slm_liquid.format_train import ALT_A, ALT_B, ARMS, FOLLOWUP, assignments, practice
from dev_slm_liquid.wheels import RINGS


class Words:
    names = [w for ring in RINGS for w in ring] + [
        "then",
        "hold",
        "\n",
        *FIRST,
        *SECOND,
        *ALT_A,
        *ALT_B,
        "hot",
        "cold",
        "summer",
        "winter",
    ]

    def token_to_id(self, word):
        return 17 + self.names.index(word)

    def encode(self, text):
        return [self.token_to_id("\n" if w == "#" else w) for w in text.replace("\n", " # ").split()]


def sample():
    with (
        patch("dev_slm_liquid.format_train.STEPS", 6),
        patch("dev_slm_liquid.interaction_train.STEPS", 6),
        patch("dev_slm_liquid.context_play.STEPS", 6),
    ):
        return practice(Words(), 1701)


def test_same_latent_plays_and_matched_position_counts():
    separate, mixed = assignments(6, 1701)
    assert torch.equal(separate[:, :, :1].expand_as(mixed), separate)
    assert torch.equal(separate.sort(1).values, mixed.sort(1).values)
    assert (mixed != separate).any()
    rows = sample()
    verify(Words(), rows)
    assert torch.equal(rows["mixed"], sample()["mixed"])
    for name in ("mixed", "separate"):
        decoded, codes = canonical(Words(), rows[name][::3])
        assert torch.equal(decoded, rows["fixed"][::3])
        assert codes[0, :, 0].unique().numel() == 12
    rows["shuffled"][0, 0, 3] += 1
    with pytest.raises(ValueError, match="shuffled"):
        verify(Words(), rows)


def test_reject_reserved_orders_and_double_replacements():
    rows = sample()
    tok = Words()
    bad = rows["fixed"][::3].clone()
    bad[0, 0, :3] = bad[0, 0, [2, 0, 1]]
    with pytest.raises(ValueError, match="arrangement"):
        canonical(tok, bad)
    bad[0, 0, :3] = torch.tensor(tok.encode("red high light"))
    with pytest.raises(ValueError, match="vocabulary"):
        canonical(tok, bad)
    rows["mixed"][2, 0, 0] += 1
    with pytest.raises(ValueError, match="rehearsal"):
        verify(tok, rows)


def decode(words, code):
    start, first, second = [words[code.index(c)] for c in "XAB"]
    a, b = LEXICONS[int(code[3])]
    return start, a.index(first), b.index(second)


def test_identical_rules_and_answers_in_all_presentations():
    assert validate(Words()) == 1440
    reference = trials("original")
    for name, (record, query) in FORMATS.items():
        for row, original in zip(trials(name), reference, strict=True):
            x, a, b = decode(row.prompt.splitlines()[-1].split(), query)
            assert (x, a, b) == decode(original.prompt.splitlines()[-1].split(), "XAB0")
            assert row.answer == original.answer
            target = next(w for w in RINGS if x in w)
            source = RINGS[(RINGS.index(target) + 2) % 4]
            directions = []
            for move, prior in zip(
                "".join(row.records).splitlines(), "".join(original.records).splitlines(), strict=True
            ):
                words = move.split()
                start, left, right = decode(words, record)
                assert (start, left, right) == decode(prior.split(), "XAB0") and words[-1] == prior.split()[-1]
                if (left, right) == (a, b):
                    directions.append((source.index(words[-1]) - source.index(start)) % 3)
            assert directions == [(target.index(row.answer) - target.index(x)) % 3] * 3


def test_changed_only_the_requested_tokens():
    base = trials("original")[0].prompt.split()
    for name, n in (("reverse_records", 24), ("reverse_query", 2), ("combined_query", 2), ("combined", 26)):
        current = trials(name)[0].prompt.split()
        assert sum(a != b for a, b in zip(base, current, strict=True)) == n
    assert trials("original")[0].prompt.split()[-3:][::-1] == trials("BAX")[0].prompt.split()[-3:]


def test_overlap_counts_identical_groups_not_just_totals():
    def panel(ids):
        return {"solved": ids, "4": [16, 8, 2, 2, 96]}

    row = {"panels": {"original": panel([1, 4]), "x": panel([1, 3]), "y": panel([3, 4])}}
    assert overlap(row, ["x"]) == 1
    assert overlap(row, ["x", "y"]) == 0
    row["panels"]["x"]["solved"] = [1, 1]
    with pytest.raises(ValueError, match="group ids"):
        overlap(row, ["x"])


def test_format_card_recomputes_scores_and_control_comparisons():
    path = Path(__file__).resolve().parents[1] / "reports" / "bi_liquid_formats.json"
    report = json.loads(path.read_text())
    assert set(report["seeds"]) == {"1701", "1702", "1703"}
    assert report["prompts"] == validate(Words())
    assert report["positions"] == 768 * 32 * 59
    assert report["formats"] == {k: list(v) for k, v in FORMATS.items()}
    runs = list(report["seeds"].values())
    assert combine(runs) == report["results"]
    for r in runs:
        assert len({r["arms"][k]["stream"] for k in (*ARMS, *FOLLOWUP)}) == 6
        for row in r["arms"].values():
            assert set(row["panels"]) == set(FORMATS)
            assert 0 < row["entries"] <= 3_000_000
            for p in row["panels"].values():
                assert 0 <= p["4"][3] <= p["4"][2] == len(set(p["solved"])) <= 12
                if "suffix" in p:
                    assert p["suffix"][1] == 0


def test_followup_changes_only_the_covered_position_and_preserves_shuffle():
    rows = sample()
    for k, other in zip(("mixed", "shuffled"), FOLLOWUP, strict=True):
        a, b = (rows[name][::3].reshape(-1, 5) for name in (k, other))
        middle = (a[:, 1] >= 17) & (a[:, 1] < 29)
        assert middle.sum() * 4 == len(a)
        assert torch.equal(a[~middle], b[~middle])
        assert torch.equal(a[middle][:, [2, 1, 0, 3, 4]], b[middle])
    rows["positions_null"][0, 0, 3] += 1
    with pytest.raises(ValueError, match="more than"):
        verify(Words(), rows)
