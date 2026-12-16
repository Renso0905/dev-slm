"""CPU checks for the standalone M16-D readout."""

import pytest

from dev_slm.eval.m16d import BUDGET, prepare, score, unique_match

FACTS = ["rock is called dance.", "tree is called paper."]
QUERY = "Question: What is rock called?\nAnswer:"


class Tokenizer:
    def encode(self, text):
        return list(range(len(text.split())))


def test_match_follows_subject_and_abstains_on_ambiguity():
    assert unique_match(QUERY, FACTS) == 0
    assert unique_match(QUERY, FACTS[::-1]) == 1
    assert unique_match(QUERY, ["tree is called dance.", "rock is called paper."]) == 1
    assert unique_match("In these notes, what name is given to tree?", FACTS) == 1
    for q in ("What is it called?", "rock or tree?", "rocky"):
        assert unique_match(q, FACTS) is None
    assert unique_match(QUERY, FACTS + ["rock is also known as stone."]) is None
    assert unique_match(QUERY, ["rock is called paper.", "rock is called dance."]) is None


def test_filter_and_offsets_preserve_padding_and_null_slot():
    tok = Tokenizer()
    facts = FACTS[::-1]
    original, zeros = prepare(QUERY, facts, "original", tok)
    assert zeros == [0.0] * (BUDGET + 1)
    assert prepare(QUERY, facts, "filter", tok) == ([original[1]], zeros)
    assert prepare(QUERY, facts, "boost", tok) == (original, [0.0] * 4 + [4.0] * 4 + zeros[8:])
    assert prepare(QUERY, facts, "uniform", tok) == (original, [4.0] * 8 + zeros[8:])
    for mode in ("filter", "boost"):
        assert prepare("What is it called?", facts, mode, tok) == (original, zeros)
    with pytest.raises(ValueError, match="budget"):
        prepare(QUERY, ["word " * (BUDGET + 1)], "original", tok)


def test_score_distinguishes_individual_and_complete_swaps():
    answers = ["dance", "paper", "paper", "dance"] * 2
    replies = ["Dance.", "PAPER", "paper", "dance"] + ["dance"] * 4
    assert score(replies, answers) == {"free": 6, "complete": 1}
    with pytest.raises(ValueError):
        score(replies[:-1], answers)
    with pytest.raises(ValueError):
        score(replies[:-1], answers[:-1])
