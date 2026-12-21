"""Matched rehearsal windows, frozen causal probes and Bi-Liquid BACA v6.8B results."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v65_evidence import measure
from dev_slm_liquid.v68_receiver import evaluate
from dev_slm_liquid.v68b_eval import TRACE, assess, cache, check_control, validate
from dev_slm_liquid.v68b_repeat import MATCHES
from dev_slm_liquid.v68b_train import ARMS, END, LAST, NEW, SEEDS, START, STEPS, permutation, windows
from dev_slm_liquid.v68b_unit import contrast


def test_signed_response_keeps_reverse_conventions_and_ties():
    gains = torch.tensor([-2.0, 1.0, 0.0, -1.0])
    direction = torch.tensor([1.0, -1.0, 1.0, -1.0])
    assert contrast(gains, direction) == dict(signed=0.5, magnitude=1.0, prefers_negative=0.5)
    assert contrast(-gains, direction) == dict(signed=-0.5, magnitude=1.0, prefers_negative=0.25)


def streams():
    return {s: torch.arange(LAST) + 10000 * s for s in (*SEEDS, NEW)}


def test_exchange_and_reorder_preserve_batch_types_and_targets():
    original = streams()
    order = permutation()
    slots = torch.arange(96)
    assert torch.equal(order.sort().values, slots)
    assert torch.equal(order % 3 == 2, slots % 3 == 2)
    assert (order != slots).sum() == 94
    for seed in SEEDS:
        arms = windows(original, seed)
        assert tuple(arms) == ARMS
        assert torch.equal(arms["reordered"], arms["original"][order])
        assert torch.equal(arms["independent"], original[NEW][START:END])
        assert len({digest(v) for v in arms.values()}) == 4
    for a, b in MATCHES:
        assert torch.equal(windows(original, 6301)[a], windows(original, 6302)[b])


def test_manifest_rejects_wrong_history_window_suffix_and_budget():
    data = streams()
    info = dict(
        seed=6301,
        arm="exchanged",
        targets=1812480,
        window=digest(data[6302][START:END]),
        suffix=digest(data[6301][END:]),
        hashes=dict.fromkeys(STEPS),
    )
    validate(info, 6301, "exchanged", data)
    for key, value in dict(
        seed=6302, window=digest(data[6301][START:END]), suffix=digest(data[6302][END:]), targets=1812481, hashes={}
    ).items():
        with pytest.raises(ValueError, match="Unmatched"):
            validate({**info, key: value}, 6301, "exchanged", data)


@torch.inference_mode()
def test_only_later_first_layer_reproduces_whole_block_when_it_is_the_only_change():
    early = path(Context6.build(fixture(), "depth"), 5).eval()
    late = deepcopy(early)
    late.core.base.step[0].weight[:, 384:].mul_(-1)
    ids, y = questions()
    d = torch.tensor([1.0, -1.0] * 4)
    before = [_fingerprint(m) for m in (early, late)]
    cached = cache(early, ids)
    row = assess(early, late, cached, y, d, detail=True)
    old = evaluate([early, late], ids, y, ["0010", "1111"])
    check_control(row, old)
    assert row["first"] == row["fc"] == row["recurrence"]
    assert row["receiver"] == old["cells"]["0.1111"]["D"]
    assert row["reversed"] == measure(late, ids, y, d, True)["reversed"]
    assert before == [_fingerprint(m) for m in (early, late)]


def test_archived_forks_share_history_and_suffix_and_reproduce_originals():
    card = read(Path("reports/bi_liquid_v68b.json"))
    old = read(TRACE)
    unit = read(Path("reports/bi_liquid_v68b_unit.json"))
    assert unit["prompts"] == card["prompts"]
    repeat = read(Path("reports/bi_liquid_v68b_repeat.json"))
    assert card["prompts"] == old["prompts"] != repeat["prompts"]
    assert card["labels"] == old["labels"]
    records = card["records"]
    assert set(records) == set(repeat["records"]) == {"6301", "6302"}
    for seed, arms in records.items():
        assert set(arms) == set(repeat["records"][seed]) == set(ARMS)
        assert len({r["window"] for r in arms.values()}) == 4
        assert len({r["suffix"] for r in arms.values()}) == 1
        assert len({r["hashes"]["1344"] for r in arms.values()}) == 1
        assert len({r["hashes"]["1440"] for r in arms.values()}) == 4
        for arm, info in arms.items():
            assert info["seed"] == int(seed) and info["arm"] == arm
            assert info["targets"] == 1812480
            assert list(map(int, info["losses"])) == list(range(1440, 2305, 96))
            assert tuple(map(int, info["hashes"])) == tuple(map(int, info["trace"])) == STEPS
            assert info["trace"]["1344"] == arms["original"]["trace"]["1344"]
            assert set(repeat["records"][seed][arm]) == {"1440", "2304"}
            for step, probe in unit["records"][seed][arm].items():
                assert probe["full"]["prefers_negative"] == info["trace"][step]["prefers_negative"]
            for step, row in info["trace"].items():
                for mode in ("native", "corrected", "reversed"):
                    scores = row[mode]
                    assert 0 <= scores["groups"] * 8 <= scores["pairs"] * 2 <= scores["words"] <= 2400
                if arm == "original" and step in old["records"][seed]:
                    check_control(row, old["records"][seed][step])
    for a, b in MATCHES:
        assert records["6301"][a]["window"] == records["6302"][b]["window"]
