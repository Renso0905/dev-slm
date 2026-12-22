"""Independent checks of frozen v6.5 counterfactuals and relational panels."""

from pathlib import Path

import torch
from test_liquid_formats import Words
from test_liquid_v49 import fixture

from dev_slm.eval.generalization import _fingerprint
from dev_slm_liquid.balance_probe import fresh
from dev_slm_liquid.v5_report import read
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_expand import PLAN
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v64_eval import CONDITIONS
from dev_slm_liquid.v64_train import REFERENCE_63
from dev_slm_liquid.v65 import decode, encode, intervene, interventions, panel, readout
from dev_slm_liquid.v65_panels import conflict, load_panels, routes, twin
from dev_slm_liquid.wheels import symbols


def questions():
    tok = Words()
    rows = fresh("original")[:8]
    return torch.tensor([tok.encode(r.prompt) for r in rows]), torch.tensor(
        [tok.encode(" " + r.answer)[0] for r in rows]
    )


def test_visible_cues_alone_route_and_single_conflict():
    ids, _ = questions()
    same, wrong = routes(ids)
    assert (same.sum(1) == 3).all() and (wrong.sum(1) == 3).all() and not (wrong & same).any()
    assert torch.equal(same, twin(same))
    changed = ids.clone()
    changed[:, 3:60:5] = 0
    assert all(torch.equal(x, y) for x, y in zip(routes(changed), (same, wrong), strict=True))
    for last in (False, True):
        modified = conflict(ids, last)
        assert ((modified != ids).sum(1) == 1).all()
        for i, row in enumerate(same):
            j = row.nonzero().flatten()[-1 if last else 0]
            assert modified[i, 5 * j + 3] == ids[i ^ 1, 5 * j + 3]


@torch.inference_mode()
def test_interventions_match_complete_forward_and_preserve_state():
    model = path(Context6.build(fixture(), "depth"), 5)
    before = _fingerprint(model)
    ids, labels = questions()
    out, f, v, p, _ = encode(model, ids, False)
    actual = model.embedder.project_logits(model.forward_hidden(ids, num_loops=4)[0][:, -1])
    torch.testing.assert_close(decode(model, out), actual)
    torch.testing.assert_close(intervene(model, out, f, readout(v, p)), actual, atol=2e-5, rtol=1e-5)

    def perfect(depth, attention):
        assert depth == 1
        attention[:, -1].zero_()
        attention[:, -1, 3:60:5] = routes(ids)[0].float() / 3

    x = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    x = model.transform(model.input_block, x, "pre")
    expected = model.core(x, 4, trace=perfect)
    assert torch.equal(out[:, :-1], expected[:, :-1])
    logits, metrics, _ = interventions(model, ids, True, torch.stack((twin(v), p), 1))
    torch.testing.assert_close(logits["donor_attention"], actual, atol=2e-5, rtol=1e-5)
    assert torch.equal(logits["donor_writes"], logits["donor_context"])
    torch.testing.assert_close(logits["oracle"], decode(model, expected), atol=2e-5, rtol=1e-5)
    assert torch.equal(logits["swap"], logits["familiar_values"])
    assert (metrics["E0_b"][:, 1] == 1).all()
    assert (metrics["E0_pair"][:, 1] == 0.5).all()
    summary, _ = panel(model, ids, labels, full=True, conflicts=True)
    assert summary["natural"]["words"] == int((actual.argmax(-1) == labels).sum())
    assert _fingerprint(model) == before and all(p.grad is None for p in model.parameters())


def test_binding_load_has_balanced_truth_tables_fixed_geometry_and_no_answer_leaks():
    tok = Words()
    rings, _, _ = symbols(tok)
    panels = load_panels(tok)
    base = panels[1][0]
    assert list(panels) == list(range(1, 6))
    for k, (ids, y) in panels.items():
        assert torch.equal(ids[:, -3:], base[:, -3:])
        moves = ids[:, :60].reshape(-1, 12, 5)
        assert torch.equal(moves[..., :3], base[:, :60].reshape(-1, 12, 5)[..., :3])
        assert not (ids == y[:, None]).any() and (y != twin(y)).all()
        assert torch.equal(ids[::2, :60].reshape(-1, 5, 60), ids[::10, None, :60].expand(-1, 5, -1))
        # Decode the ring directions independently of the generator.
        index = torch.zeros(100, dtype=torch.long)
        index[rings] = torch.arange(3)
        direction = (index[y] - index[ids[:, -3]]) % 3
        evidence = (index[moves[..., 3]] - index[moves[..., 0]]) % 3
        selected = (moves[..., 1:3] == ids[:, None, -2:]).all(-1)
        assert (selected.sum(1) == 2).all()
        assert (evidence[selected].view(-1, 2) == direction[:, None]).all()
        patterns = direction.view(-1, 5, 2).transpose(1, 2).reshape(-1, 5)
        distinct, count = torch.unique(patterns, dim=0, return_counts=True)
        assert len(distinct) == 2**k and (count == 384 // (2**k)).all()


def test_archived_panel_uses_all_paired_fits_and_reproduces_group_totals():
    report = read(Path("reports/bi_liquid_v65.json"))
    assert report["depth"] == 4 and report["gain"] == 0.625
    assert set(report["records"]) == set(CONDITIONS)
    assert set(report["loads"]) == set("12345")
    controls = [r["fingerprint"] for r in read(REFERENCE_63)["records"]]
    assert [r["fingerprint"] for r in report["records"]["control"]] == controls
    assert len({r["fingerprint"] for rows in report["records"].values() for r in rows}) == 24
    # Familiar, held out, oracle, then one through five independent rules.
    published = {
        "control": [1562, 6, 19, 742, 481, 395, 272, 262],
        "remap": [1505, 1, 143, 663, 433, 373, 248, 240],
        "copy": [1307, 1, 12, 640, 401, 343, 236, 214],
        "both": [1405, 1, 88, 614, 398, 349, 245, 243],
    }
    for arm, rows in report["records"].items():
        assert [(r["reader"], r["seed"]) for r in rows] == list(PLAN)
        assert [
            sum(r["original"]["natural"]["groups"] for r in rows),
            sum(r["held"]["natural"]["groups"] for r in rows),
            sum(r["held"]["oracle"]["groups"] for r in rows),
            *(sum(r["load"][k]["natural"]["groups"] for r in rows) for k in "12345"),
        ] == published[arm]
