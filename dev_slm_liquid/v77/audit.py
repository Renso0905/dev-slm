"""Matched step-zero experiments. No optimizer, corpus or sealed evaluations."""

import argparse
import json
from pathlib import Path

import torch

from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v76.audit import QUESTION, ROWS, cases
from dev_slm_liquid.v76.diagnostics import ask as legacy_ask
from dev_slm_liquid.v76.diagnostics import read as legacy_read
from dev_slm_liquid.v76.export import restore as earlier

from .controls import ARMS
from .curriculum import MIX, Window, controlled_streams
from .diagnostics import ask, book, read
from .export import restore
from .model import V77
from .spec import Options


def decisions(model, tok):
    model.train()
    counts = dict(rejected=0, premise=0, proposal=0, rejected_with_both=0, reachable=0)
    for q, lines, y in cases():
        r = read(model, tok, q, book(tok, lines), explore=True)
        if not r.credit:
            continue
        counts["reachable"] += 1
        a, b = r.credit.terms(r.hidden.new_tensor(tok.encode(y), dtype=torch.long))
        if not torch.isfinite(a + b):
            raise RuntimeError("Invalid credit")
        counts["rejected"] += int(not r.support.sufficient)
        counts["premise"] += int(a > 0)
        counts["proposal"] += int(b > 0)
        counts["rejected_with_both"] += int(not r.support.sufficient and bool(a > 0) and bool(b > 0))
    model.eval()
    return counts


@torch.no_grad()
def panel(m, t, old):
    totals = {}
    for key in (
        "v76",
        "full",
        "no_core",
        "no_executive",
        "no_liquid",
        "no_symbolic",
        "assisted",
        "symbolic_only_policy",
        "no_memory",
        "fixed_query",
    ):
        exact = wrong = raw = 0
        for i, (q, lines, answer) in enumerate(cases()):
            r = legacy_ask(old, t, q, lines) if key == "v76" else ask(m, t, q, lines, **ARMS[key])
            exact += int(r.verified and t.decode(r.ids) == answer)
            wrong += int(r.verified and t.decode(r.ids) != answer)
            if key == "v76":
                result = legacy_read(old, t, q, book(t, lines), adaptive=True)
                seq, _ = old.decoder.choose(old, result, 8)
            else:
                result = read(m, t, q, book(t, lines), adaptive=True, **ARMS[key])
                seq, _ = m.decoder.choose(m, result, 8)
            raw += int(seq[0] == t.encode(answer)[0])
        totals[key] = dict(total=i + 1, correct=exact, wrong_verified=wrong, raw_first=raw)
    return totals


@torch.no_grad()
def challenge_case(m, t):
    question = "does machine a satisfy the cooling rule?"
    out = {}
    for part in ("amber", "silver"):
        lines = (
            ["machine a|uses|" + part, "machine a|temperature|85", "machine a|cooling|unavailable"]
            + [f"machine {i}|requires cooling above|67" for i in range(96)]
            + ["amber|requires cooling above|70", "silver|requires cooling above|90"]
        )
        index = 99 + int(part == "silver")
        for variant in ("normal", "assisted", "reversed_assisted", "missing_part", "missing_rule", "counterevidence"):
            data = lines.copy()
            if variant == "missing_part":
                data = data[1:]
            if variant == "missing_rule":
                data.pop(index)
            if variant == "counterevidence":
                data.append(part + "|requires cooling above|60")
            if variant == "reversed_assisted":
                data.reverse()
            r = ask(m, t, question, data, program_prior=float("assisted" in variant or variant == "counterevidence"))
            out[part + "_" + variant] = dict(
                verified=r.verified,
                reply=t.decode(r.ids),
                request=r.request,
                reason=r.reason,
                checks=sum(len(x["checked"]) for x in r.trace),
            )
    return out


def budgets():
    w = Window(tuple([20, 31] + [32] * 511), 1, cues=(20,))
    sources = {k: [w] * n for k, n in MIX.items()}
    arms = controlled_streams(sources, 7101, steps=192, symbols=(46,))
    ref = arms["full"]
    if any(a.layout(i) != ref.layout(i) for a in arms.values() for i in range(192)):
        raise RuntimeError("Unmatched data order")
    return dict(arms=list(arms), steps=192, positions=ref.positions, targets=ref.targets, replay_limit=ref.max_replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", *[f"v7{i}" for i in range(8)], "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    paths = [getattr(args, f"v7{i}") for i in range(8)]
    before = list(map(digest, paths))
    torch.set_num_threads(2)
    t = load(args.tokenizer)
    m = restore(args.v77)
    old = earlier(args.v76)
    for other in (old, V77.scratch()):
        if any(not torch.equal(tensor, other.state_dict()[k]) for k, tensor in m.state_dict().items()):
            raise RuntimeError("Starting weights differ")
    del other
    m.cuda()
    old.cuda()
    report = dict(
        sha256=before,
        parameters=sum(p.numel() for p in m.parameters()),
        matched_initialization=True,
        optimizer_updates=0,
        controls=budgets(),
    )
    report["credit"] = decisions(m, t)
    report["challenge"] = challenge_case(m, t)
    print(report["credit"], report["challenge"], flush=True)
    report["panels"] = panel(m, t, old)
    del old
    report["gpu"] = gpu(m, t)
    if list(map(digest, paths)) != before:
        raise RuntimeError("Export changed")
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["panels"], report["gpu"])


def gpu(m, t):
    m.cuda().train()
    torch.cuda.reset_peak_memory_stats()
    x = torch.arange(1024, device="cuda") % 200 + 20
    pages = tuple(Passage(str(i), (20 + i, 365, 50 + i, 365, 21 + i, *range(60, 87)), "fixture", 0) for i in range(8))
    x[:512] = 10
    x[511] = 20
    y = x.roll(-1)
    y[:511] = -100
    y[511:515] = x.new_tensor([20, 365, 50, 365])
    y[-1] = -100
    before = m.stamp()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        derived = read(m, t, QUESTION, book(t, ROWS, True))
        answer = torch.full((len(derived.hidden),), -100, dtype=torch.long, device="cuda")
        answer[-1] = t.encode("yes")[0]
        prediction = m.loss(derived, answer)
    prediction.backward()
    gradients = {
        name: sum(float(p.grad.float().norm()) for p in layer.parameters()) for name, layer in m.executive.heads.items()
    }
    if not all(x > 0 for x in gradients.values()):
        raise RuntimeError("Inactive head")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = m(x, 511, Book(pages), Options(rounds=6, direction="forward"))
        loss = m.loss(result, y)
    loss.backward()
    bad = [
        n
        for n, p in m.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum()
    ]
    if bad or not torch.isfinite(loss + prediction) or before != m.stamp() or result.ids.numel() != 256:
        raise RuntimeError(f"Unexpected gradient or parameter change {bad}")
    return dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="BF16",
        positions=len(x),
        rounds=len(result.slots),
        packed_tokens=result.ids.numel(),
        span_actions=len(result.spans),
        finite_nonzero_tensors_two_examples=len(list(m.parameters())),
        sum_of_parameter_gradient_norms_on_comparison=gradients,
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
    )


if __name__ == "__main__":
    main()
