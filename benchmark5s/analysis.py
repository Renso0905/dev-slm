"""Locked analysis of anonymous outcome matrices. No assignments, model or search inputs."""

import json

import numpy as np

from benchmark_v2.record import ROOT, sha
from challenge5n.probes import require
from protocol5p.analysis import balance, paired

from .final import FINAL, contract

FINAL_PIN = "258b1f366c9038618a20cf800e12c7199156ba7ecab2983d9f99bc90d424df6c"
DOSES = (0, 1, 2, 4, 8, 16)


def design():
    require(sha(FINAL) == FINAL_PIN, "Wrong final search contract")
    base, _ = contract()
    settings = json.loads((ROOT / base["independent_design"]["analysis"]).read_bytes())
    blueprint = ROOT / "configs/phase5m_blueprint.json"
    require(sha(blueprint) == settings["pins"]["configs/phase5m_blueprint.json"], "Blueprint drift")
    return settings["analysis"], json.loads(blueprint.read_bytes())["diagnostics"]


def boolean(a, shape):
    require(
        isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.shape == shape, "Expected complete boolean indicators"
    )


def main_panel(correct, support, controls, ancestors, *, audit):
    """Last two axes are access (fixed then supplied) and six turns in the original SIX order."""
    plan, _ = design()
    require(
        audit
        == dict(complete=True, oracles_agree=True, scope_clean=True, exposure_clean=True, checkpoint_precommitted=True)
        and all(v is True for v in audit.values()),
        "Technical audit required",
    )
    shape = (4, 16, 8)
    boolean(correct, shape + (2, 6))
    boolean(support, correct.shape)
    require(support[..., 1, :].all(), "Incomplete supplied evidence")
    require(set(controls) == set(plan["controls"]), "Incomplete controls")
    indicators = [
        (correct[..., 0, :] & support[..., 0, :]).all(axis=-1),
        correct[..., 0, :].all(axis=-1),
        correct[..., 1, :].all(axis=-1),
    ]
    for key in plan["controls"]:
        boolean(controls[key], shape + (6,))
        indicators.append(controls[key].all(axis=-1))
    values = np.stack(indicators, axis=-1)
    result = paired(values, ancestors, plan)
    return dict(
        intervals=result,
        raw_gap_positive_lower_bound=result["raw_gap"]["lower"] > 0,
        jointly_supported=int((values[..., 0] & values[..., 2]).sum()),
        unsupported_turns=int((~support).sum()),
        denominators=dict(families=512, turns=6144),
        release_decision=None,
    )


def acquisition(correct):
    boolean(correct, (4, 32, 6, 2))

    def rates(panel):
        action = panel.mean(axis=(0, 2))
        both = panel.all(axis=-1).mean(axis=0)
        return dict(
            actions=action.tolist(),
            both_orders=both.tolist(),
            sustained=next((dose for i, dose in enumerate(DOSES) if dose >= 2 and min(action[i:]) >= 0.8), "over 16"),
        )

    return dict(doses=list(DOSES), pooled=rates(correct.reshape(-1, 6, 2)), domains=[rates(block) for block in correct])


def diagnostics(data):
    _, spec = design()
    groups = [*spec["foundation"], *spec["relational"]]
    require(set(data) == {*groups, "acquisition"}, "Missing diagnostic")
    result = {}
    for name in groups:
        block = data[name]
        boolean(block, (4, 32, 4))
        result[name] = dict(
            correct=int(block.sum()),
            complete=int(block.all(axis=-1).sum()),
            complete_by_domain=block.all(axis=-1).sum(axis=1).tolist(),
            families=128,
            turns=512,
        )
    return dict(groups=result, acquisition=acquisition(data["acquisition"]), responses=7168)


def rehearsal():
    # Counts and binary outcomes only. No worlds, prompts or private identifiers.
    plan, spec = design()
    ids = np.arange(512).reshape(4, 16, 8)
    outcomes = np.ones((4, 16, 8, 2, 6), dtype=bool)
    outcomes[..., 0, 0] = ids % 8 < 5
    outcomes[..., 1, 1] = ids % 8 < 6
    support = np.ones_like(outcomes)
    support[..., 0, 2] = ids % 8 != 4
    shortcuts = {key: np.broadcast_to((ids % 8 < 4)[..., None], ids.shape + (6,)) for key in plan["controls"]}
    shortcuts["last"] = ~shortcuts["first"]
    result = main_panel(
        outcomes,
        support,
        shortcuts,
        ids,
        audit=dict(
            complete=True, oracles_agree=True, scope_clean=True, exposure_clean=True, checkpoint_precommitted=True
        ),
    )
    require(
        result["intervals"]["raw_gap"]["estimate"] == 0.125 and result["unsupported_turns"] == 64, "Estimator drift"
    )
    data = {k: np.zeros((4, 32, 4), dtype=bool) for k in (*spec["foundation"], *spec["relational"])}
    data["acquisition"] = np.zeros((4, 32, 6, 2), dtype=bool)
    data["acquisition"][:, :, :4, :] = True
    data["acquisition"][:, :, 5, :] = True
    demo = diagnostics(data)
    require(demo["acquisition"]["pooled"]["sustained"] == 16, "Non-sustained dose credited")
    return dict(
        synthetic_only=True,
        main=result,
        balance=balance(),
        diagnostic_responses=demo["responses"],
        acquisition_sentinel=demo["acquisition"]["pooled"]["sustained"],
    )
