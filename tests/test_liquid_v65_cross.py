"""Factor isolation, frozen evaluation and paired contrasts in the 6301/6302 cross."""

import json
from pathlib import Path

import pytest
import torch
from test_liquid_v49 import fixture
from test_liquid_v65 import questions

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.nextlat_v49 import digest
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v6_train import POSITIONS
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v63_matcher import LENGTHS, TARGETS, build
from dev_slm_liquid.v65 import intervene, panel
from dev_slm_liquid.v65_cross import HISTORY, READER, SEEDS, cells, check_inputs, tag, validate_start
from dev_slm_liquid.v65_cross_eval import contrasts, probe
from dev_slm_liquid.v65_seed import capture
from dev_slm_liquid.wheel_pool import PooledCore


def test_only_match_changes_with_initialization():
    parent = fixture().requires_grad_(False)
    wheel = PooledCore()
    starts = {i: build(parent, wheel, i, "control") for i in SEEDS}
    paired = {str(i): dict(start=_fingerprint(m)) for i, m in starts.items()}
    pin = dict(
        parents={str(READER): dict(paired=paired)},
        matchers={str(i): _fingerprint(m.core.match) for i, m in starts.items()},
    )
    for init, stream in cells():
        model = build(parent, wheel, init, "control")
        validate_start(model, init, pin)
        if init != stream:
            with pytest.raises(ValueError, match="Wrong matcher"):
                validate_start(model, stream, pin)
            other = starts[stream].state_dict()
            assert [k for k, v in model.state_dict().items() if not torch.equal(v, other[k])] == ["core.match.weight"]


def test_stream_checks_all_stages_and_rejects_relabeling():
    data = {i: {k: torch.full((n, 1), i) for k, n in LENGTHS.items()} for i in SEEDS}
    paired = {str(i): dict(streams={k: digest(v) for k, v in rows.items()}) for i, rows in data.items()}
    for init, stream in cells():
        check_inputs(data[stream], stream, dict(paired=paired))
        if init != stream:
            with pytest.raises(ValueError, match="Wrong training stream"):
                check_inputs(data[init], stream, dict(paired=paired))
    with pytest.raises(ValueError, match="Stage drift"):
        check_inputs({}, 6301, dict(paired=paired))


def test_conditional_effects_do_not_exchange_axes():
    assert set(cells()) == {(6301, 6301), (6301, 6302), (6302, 6301), (6302, 6302)}
    example = {tag(6301, 6301): 2, tag(6302, 6301): 10, tag(6301, 6302): 5, tag(6302, 6302): 20}
    assert contrasts(example) == dict(matcher={6301: 8, 6302: 15}, stream={6301: 3, 6302: 10}, interaction=7)


def test_frozen_probe_replays_v65_without_supplying_labels_to_routing():
    model = path(Context6.build(fixture(), "depth"), 5)
    ids, y = questions()
    new = ids.clone()
    new[:, 1::5] += 100
    new[:, 2::5] += 100
    before = _fingerprint(model)
    ref, _ = panel(model, new, y, full=True)
    got = probe(model, (ids, new), y, torch.tensor([-1.0, 1.0] * 4))
    for name in ("natural", "oracle", "mass"):
        assert got[name] == ref[name]
    with torch.inference_mode():
        out, q, natural, corrected = capture(model, new)
        for name, c in (("invert_natural", natural), ("invert_oracle", corrected)):
            prediction = intervene(model, out, q, -c).argmax(1)
            assert got[name]["words"] == int((prediction == y).sum())
    assert 0 <= got["code"]["aligned"] <= 1 and 0 <= got["code"]["reverses"] <= 1
    assert _fingerprint(model) == before


def test_report_preserves_controls_and_conditional_contrasts():
    report = read(Path("reports/bi_liquid_v65_cross.json"))
    old = read(HISTORY)
    assert all(report[k] == old[k] for k in ("depth", "gain", "prompts", "labels"))
    assert report["reader"] == READER and report["targets_per_fit"] == TARGETS + POSITIONS
    rows = report["records"]
    assert set(rows) == {tag(i, j) for i, j in cells()}
    flipped = rows[tag(6301, 6302)]["remap"]
    assert [flipped[k]["invert_oracle"]["groups"] for k in ("archive", "reordered")] == [204, 202]
    assert flipped["archive"]["invert_natural"]["groups"] == 0
    assert flipped["archive"]["code"]["aligned"] == 0
    for stage in (*LENGTHS, "remap"):
        assert len({r[stage]["fingerprint"] for r in rows.values()}) == 4
        counts = {k: r[stage]["archive"]["oracle"]["groups"] for k, r in rows.items()}
        assert json.loads(json.dumps(contrasts(counts))) == report["corrected_group_contrasts"][stage]
        for seed in SEEDS:
            ref = old["records"][stage][str(seed)]
            record = rows[tag(seed, seed)][stage]
            assert record["fingerprint"] == ref["fingerprint"]
            if stage == "rehearsal":
                assert report["rehearsal_replays"][str(seed)] == ref["fingerprint"]
            for view in ("archive", "reordered") if stage == "remap" else ("archive",):
                for condition in ("natural", "oracle", "familiar"):
                    assert record[view][condition]["groups"] == ref[view]["scores"][condition]["groups"]
