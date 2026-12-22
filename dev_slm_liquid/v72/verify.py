"""Reproduce the audit witnesses at step zero and check a synthetic CUDA backward pass."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v71.export import restore as previous
from dev_slm_liquid.v71.verify import digest

from .export import restore
from .model import V72
from .spec import Options


@torch.no_grad()
def witnesses(tok, old, model):
    def book(*lines):
        return Book(tuple(Passage(str(i), tuple(tok.encode(s)), "fixture", i) for i, s in enumerate(lines)))

    x = torch.tensor(tok.encode("button", add_bos=True))
    end = len(x) - 1
    conflict = book("button|color|blue", "button|color|green")
    first = Book(conflict.pages[:1])
    opts = Options(budget=len(first.pages[0].ids))
    results = {}
    for label, m in (("v7.1", old), ("v7.2", model)):
        kw = {"tokenizer": tok} if label == "v7.2" else {}
        r = m(x, end, conflict, opts, **kw)
        only = m(x, end, first, opts, **kw)
        delta = float((r.slots[-1] - only.slots[-1]).abs().max())
        if (delta == 0) != (label == "v7.2"):
            raise RuntimeError("Conflict control drift")
        y = torch.full_like(x, -100)
        y[-1] = tok.encode("blue")[0]

        def score():
            z = m(x, end, conflict, **kw)
            return m.loss(z, y).item(), m.probabilities(z)

        base, p = score()
        handle = m.control.register_forward_hook(lambda _, args, out: out[..., [0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10]])
        try:
            swapped, q = score()
        finally:
            handle.remove()
        if (abs(base - swapped) > 1e-6) != (label == "v7.2"):
            raise RuntimeError("Action objective control drift")
        edges = []
        for texts in (
            ("button|color|blue", "blue|means|open"),
            ("button | color | blue", "blue | means | open"),
            ("The button is blue.", "Blue means open."),
        ):
            z = m(x, end, book(*texts), **kw)
            edges.append(sum("edge" in t for t in z.trace))
            if label == "v7.2" and (not z.support.accepts(tok.encode("open")) or z.support.accepts(tok.encode("shut"))):
                raise RuntimeError("Endpoint mismatch")
        subjects = m(x, end, book("The button is blue.", "The lever is green."), **kw)
        if edges != ([2, 2, 2] if label == "v7.2" else [2, 0, 0]) or len(subjects.banks) != (
            2 if label == "v7.2" else 1
        ):
            raise RuntimeError("Parser control drift")
        results[label] = dict(
            tight_pack_slot_delta=delta,
            loss=base,
            swapped_answer_clarify_loss=swapped,
            max_probability_delta=float((p - q).abs().max()),
            hops_compact_spaced_prose=edges,
            distinct_prose_subjects=len(subjects.banks),
        )
    fresh = V72.scratch().eval()
    for b in (Book(), first):
        a, c = [m.probabilities(m(x, end, b, tokenizer=tok)) for m in (model, fresh)]
        if not torch.equal(a, c):
            raise RuntimeError("Export drift")
    r = model(x, end, conflict, replace(opts, grounded=True), tokenizer=tok)
    if r.action != "clarify":
        raise RuntimeError("Unresolved conflict")
    return results


def probe(model):
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(1024, device="cuda") % 200 + 20
    pages = tuple(Passage(str(i), (20 + i, 365, 50 + i, 365, 21 + i, *range(60, 87)), "fixture", 0) for i in range(8))
    book = Book(pages)
    x[:512] = 10
    x[511] = 20
    y = x.roll(-1)
    y[:511] = -100
    y[511:515] = x.new_tensor([20, 365, 50, 365])
    y[-1] = -100
    before = model.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(x, 511, book, Options(rounds=6, direction="forward"))
        loss = model.loss(result, y)
    loss.backward()
    bad = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    if bad or not torch.isfinite(loss) or before != model.stamp() or result.ids.numel() != 256:
        raise RuntimeError(f"Unexpected gradient or parameter change {bad}")
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="BF16 autocast",
        positions=len(x),
        rounds=len(result.slots),
        packed_tokens=result.ids.numel(),
        span_actions=len(result.spans),
        finite_gradient_tensors=len(list(model.parameters())),
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "v70", "v71", "v72", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = (args.v70, args.v71, args.v72)
    before = list(map(digest, paths))
    m = restore(args.v72)
    observations = witnesses(load(args.tokenizer), previous(args.v71), m)
    cuda = probe(m.cuda())
    if before != list(map(digest, paths)):
        raise RuntimeError("A checkpoint changed")
    data = dict(
        schema="v7.2-step-zero",
        parameters=m.spec.count(),
        ledger=m.spec.ledger(),
        optimizer_updates=0,
        exact_scratch_reload=True,
        sha256=dict(zip(("v7.0", "v7.1", "v7.2"), before, strict=True)),
        comparison=observations,
        cuda=cuda,
    )
    text = json.dumps(data, indent=2, allow_nan=False)
    print(text)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
