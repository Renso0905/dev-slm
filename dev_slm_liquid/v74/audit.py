"""Reproduce the step-zero engineering and ablation scorecard. No optimizer steps."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v73.audit import book, distractors
from dev_slm_liquid.v73.export import restore as previous
from dev_slm_liquid.v73.session import generate as prior_session

from .export import restore
from .model import V74
from .retention import interference, retention
from .session import generate
from .spec import Options


@torch.no_grad()
def sessions(tok, old, model):
    scope = Scope("press", session="test", time=8)
    results = {}
    with MemoryManager(tok) as db:
        lines = ["press|cartridge|amber", "amber|control|blue", "silver|control|green"]
        commit(
            db,
            scope,
            [
                Record("lab", str(i), "procedural" if i else "episodic", s, "fixture", start=i)
                for i, s in enumerate(lines)
            ],
        )
        for version in (1, 2):
            if version == 2:
                commit(
                    db, scope, [Record("lab", "0", "episodic", "press|cartridge|silver", "fixture", version=2, start=4)]
                )
            rows = {}
            for name, net, fn, options in [
                ("v7.3", old, prior_session, {}),
                ("v7.4", model, generate, {}),
                ("without_path_copy", model, generate, dict(options=Options(adaptive=True, path_copy=False))),
            ]:
                r = fn(net, db, scope, "press cartridge control", **options)
                rows[name] = dict(text=tok.decode(r.ids), verified=r.verified, action=r.action)
            results[version] = rows
        natural = generate(model, db, scope, "Which control does the press use?", options=Options(grounded=True))
        results["natural_language"] = dict(action=natural.action, verified=natural.verified)
    return results


def read(tok, m, **kwargs):
    x = torch.tensor(tok.encode("button color means", add_bos=True))
    data = book(tok, distractors(kwargs.pop("n", 0)))
    return m(x, len(x) - 1, data, Options(**kwargs), tokenizer=tok)


@torch.no_grad()
def interventions(tok, m):
    baseline = read(tok, m)
    original = m.probabilities(baseline)
    changes = {}
    for key in ("depth", "cooperation", "adapter", "neural_binding", "liquid_relation", "liquid_search", "path_copy"):
        other = read(tok, m, **{key: False})
        changes[key] = float((original - m.probabilities(other)).abs().max())
    if min(changes.values()) <= 0:
        raise RuntimeError("Inactive neural branch")
    ranking = {}
    for n in (0, 6, 16, 48, 96):
        ranking[n] = {}
        for name, opts in (
            ("normal", {}),
            ("no_lexical_bonus", dict(lexical=False)),
            ("pooled_only", dict(lexical=False, late_interaction=False)),
        ):
            r = read(tok, m, n=n, **opts)
            ids, _ = m.decoder.choose(m, r, 8)
            ranking[n][name] = dict(
                support=r.support.accepts(tok.encode("open")),
                emitted=tok.decode(list(ids)),
                first_pack=sum(str(i) in r.trace[0]["packed"] for i in (0, 1)),
            )
    return dict(max_probability_change=changes, chain=ranking)


def gradient_check(tok, model):
    model.train()
    # Include feasible negatives along with both links and fit only one record.
    data = book(tok, ["button|color|blue", "blue|means|open", "car|color|red", "lamp|size|big", "cat|likes|milk"])
    x = torch.tensor(tok.encode("button color means", add_bos=True))
    r = model(x, len(x) - 1, data, Options(budget=8, lexical=False), tokenizer=tok)
    y = torch.full_like(r.prefix, -100)
    y[-1] = tok.encode("open")[0]
    scores = torch.autograd.grad(model.loss(r, y), [p.scores for p in r.pools])
    output = []
    for p, t, g in zip(r.pools, r.trace, scores, strict=True):
        pair = [float(g[p.origins.index(key)]) for key in ("0", "1")]
        if max(pair) >= 0 or len(t["packed"]) != 1:
            raise RuntimeError("Missing retrieval signal")
        output.append(dict(packed=t["packed"], gradient=pair))
    return output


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
    bad = [
        n
        for n, p in model.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum()
    ]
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
        finite_nonzero_gradient_tensors=len(list(model.parameters())),
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "v70", "v71", "v72", "v73", "v74", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = (args.v70, args.v71, args.v72, args.v73, args.v74)
    before = list(map(digest, paths))
    tok = load(args.tokenizer)
    old = previous(args.v73)
    model = restore(args.v74)
    fresh = V74.scratch().eval()
    if any(not torch.equal(p, fresh.state_dict()[n]) for n, p in model.state_dict().items()):
        raise RuntimeError("Scratch export drift")
    del fresh
    data = dict(
        schema="v7.4-step-zero",
        parameters=sum(p.numel() for p in model.parameters()),
        ledger=model.spec.ledger(),
        sha256=dict(zip(("v7.0", "v7.1", "v7.2", "v7.3", "v7.4"), before, strict=True)),
        optimizer_updates=0,
        exact_scratch=True,
        sessions=sessions(tok, old, model),
        retention=retention(tok, model),
        interference={
            "v7.3": interference(tok, old),
            "v7.4": interference(tok, model),
            "v7.4_without_protection": interference(tok, model, protect=False),
        },
        interventions=interventions(tok, model),
        retrieval_gradients=gradient_check(tok, model),
        gpu=probe(model.cuda()),
    )
    if before != list(map(digest, paths)):
        raise RuntimeError("Checkpoint changed")
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data["sessions"], data["retention"], data["gpu"])


if __name__ == "__main__":
    main()
