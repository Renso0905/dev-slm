"""Step-zero interventions and loss gradients, separate from unforced accuracy."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v76.audit import QUESTION, ROWS

from .decoder import accepts
from .diagnostics import book, interventions, read
from .export import restore


@torch.no_grad()
def interventions_report(m, t):
    fields = dict(
        decompose="tree",
        operation="operator",
        hypothesis="hypothesis",
        query="candidates",
        synthesis="proposed",
        missing="request",
        relation="edge",
    )
    out = {}
    for name, (a, b) in interventions(m, t).items():
        field = fields[name]
        if a[field] == b[field]:
            raise RuntimeError(name + " unchanged")
        if name in ("operation", "hypothesis", "synthesis") and (not a["verified"] or b["verified"]):
            raise RuntimeError("Verifier did not separate forced decisions")
        out[name] = dict(field=field, first=a[field], second=b[field], verified=[a["verified"], b["verified"]])
    return out


def gradients(m, t):
    m.train()
    data = book(t, ROWS + ["spare|limit|5"])
    r = read(m, t, QUESTION, data)
    a, b = r.credit.terms(torch.tensor(t.encode("yes"), device=m.initial.device))
    names, logits = r.credit.evidence[0]
    groups = {"core": list(m.core.parameters()), "query": list(m.executive.heads["query"].parameters())}
    grads = torch.autograd.grad(
        a + b, (logits, r.credit.operation, r.credit.hypothesis, *groups["core"], *groups["query"])
    )
    rows = {k: float(v) for k, v in zip(names, grads[0], strict=True)}
    if rows["0"] >= 0 or rows["1"] >= 0 or rows["2"] <= 0:
        raise RuntimeError("The two premises must gain score relative to the distractor")
    if any(g[0] >= 0 or g[1] <= 0 for g in grads[1:3]):
        raise RuntimeError("Incorrect score gradient")
    cut = 3 + len(groups["core"])
    m.eval()
    return dict(
        support=r.support.reason,
        premise_loss=float(a.detach()),
        proposal_loss=float(b.detach()),
        first_pass_score_gradients=rows,
        operation=grads[1].tolist(),
        hypothesis=grads[2].tolist(),
        core_norm_sum=sum(float(g.norm()) for g in grads[3:cut]),
        query_norm_sum=sum(float(g.norm()) for g in grads[cut:]),
    )


@torch.no_grad()
def synthesis(m, t):
    q = "sum of north count and south count"
    r = read(m, t, q, book(t, ["north|count|12", "south|count|9"]), program_prior=1.0, explain=True)
    word, copy, span = m.decoder.routes(m, r, r.hidden[-1:], r.ids.new_tensor([r.boundary]))
    checks = {x: accepts(r, t, t.encode(x)) for x in ["9 + 12 = 21", "the sum is 21", "8 + 13 = 21", "12 + 9 = 22"]}
    if list(checks.values()) != [True, True, False, False] or copy.any() or span.any():
        raise RuntimeError("Unexpected proof route")
    return dict(
        nonzero_vocabulary=int((word > 0).sum()),
        verifier_inputs=checks,
        generated_query_ids=r.trace[0]["generated_terms"],
        absent_from_prompt=set(t.encode(q)).isdisjoint(r.trace[0]["generated_terms"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "checkpoint", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    t = load(args.tokenizer)
    before = digest(args.checkpoint)
    m = restore(args.checkpoint, "cuda")
    report = dict(
        sha256=before,
        optimizer_updates=0,
        forced=interventions_report(m, t),
        gradients=gradients(m, t),
        synthesis=synthesis(m, t),
    )
    if before != digest(args.checkpoint):
        raise RuntimeError("Export changed")
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["gradients"], report["synthesis"])


if __name__ == "__main__":
    main()
