"""Frozen development checks. No optimizer is constructed by this module."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from dev_slm.memory.library import MemoryManager, Record, Scope
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v7.search import Book, Passage
from dev_slm_liquid.v7.session import commit
from dev_slm_liquid.v71.verify import digest
from dev_slm_liquid.v73.audit import book
from dev_slm_liquid.v74.export import restore as baseline

from .curriculum import MIX, Window, matched_arms
from .export import restore
from .memory import Memory
from .retention import retention
from .session import generate
from .spec import Options


def read(model, tok, text, data, *, memory=None, **settings):
    x = torch.tensor(tok.encode(text, add_bos=True), device=model.initial.device)
    return model(x, len(x) - 1, data, Options(**settings), tokenizer=tok, memory=memory)


@torch.no_grad()
def sessions(model, tok):
    def ask(lines, prompt, **settings):
        with MemoryManager(tok) as db:
            scope = Scope("development", time=5, session="synthetic")
            commit(db, scope, [Record(str(i), "x", "semantic", line, "fixture") for i, line in enumerate(lines)])
            r = generate(model, db, scope, prompt, options=Options(adaptive=True, grounded=True, **settings))
            return dict(
                action=r.action,
                answer=tok.decode(r.ids),
                proposed=tok.decode(list(r.proposed)),
                verified=r.verified,
                sufficient=r.sufficient,
                reason=r.reason,
            )

    fork = ["press|part|amber", "press|part|silver", "amber|control|blue", "silver|control|green"]
    branches = {n: ask(fork, "press part control", budget=n) for n in (12, 16, 20, 256)}
    branches["long"] = ask([*fork[:2], "amber|control|" + "blue " * 240, fork[3]], "press part control")
    if any(a["action"] != "clarify" or a["verified"] for a in branches.values()):
        raise RuntimeError("Unresolved branch escaped")
    return dict(
        branches=branches,
        location=ask(["Ada is in Rome."], "Where is Ada?"),
        unsupported=ask(["Ada is in Rome."], "Where does Ada live?"),
        supported=ask(["Ada lives in Rome."], "Where does Ada live?"),
        passive=ask(["Ada likes Ben."], "Who is liked by Ada?"),
        ordinary=ask(["press|cartridge|amber", "amber|control|blue"], "Which control does the press use?"),
    )


@torch.no_grad()
def interventions(model, tok):
    results = {}
    for key, changes in {
        "normal": {},
        "fixed": dict(fixed_query=True),
        "no_bonus": dict(lexical=False),
        "no_neural_binding": dict(neural_binding=False),
        "no_path_copy": dict(path_copy=False),
        "soft_only": dict(traversal=False, lexical=False),
        "empty": {},
        "no_linear_outputs": {},
        "reordered": {},
        "missing": {},
    }.items():
        hooks = []
        results[key] = {}
        try:
            if key == "no_linear_outputs":
                hooks = [
                    layer.register_forward_hook(lambda module, args, out: torch.zeros_like(out))
                    for layer in model.modules()
                    if isinstance(layer, torch.nn.Linear)
                ]
            for part, index, expected in (("amber", 1, "blue"), ("silver", 2, "green")):
                lines = [f"press|cartridge|{part}", "amber|control|blue", "silver|control|green"]
                lines += [f"unit {i}|control|press" for i in range(64)]
                data = book(tok, lines, gap=None)
                if key == "empty":
                    data = Book()
                if key == "reordered":
                    data = Book(data.pages[::-1])
                if key == "missing":
                    data = Book(tuple(p for p in data.pages if p.uid != str(index)))
                r = read(model, tok, "press cartridge control", data, adaptive=True, **changes)
                seq, _ = model.decoder.choose(model, r, 8)
                proposed = tok.decode(list(seq))
                accepted = r.action == "answer" and r.support.accepts(seq)
                results[key][part] = dict(
                    first_action=proposed,
                    correct=proposed == expected,
                    controller=r.action,
                    support=r.support.reason,
                    strict_accept=accepted,
                    fetched=[str(index) in t["fetched"] for t in r.trace],
                    admitted=[str(index) in t["packed"] for t in r.trace],
                )
        finally:
            for handle in hooks:
                handle.remove()
    return results


def credit(model, tok):
    lines = ["button|color|blue", "blue|means|open", "garage|state|open", "car|color|red"]
    r = read(model.train(), tok, "button color means", book(tok, lines, gap=None), lexical=False)
    pool = r.pools[0]
    target = torch.tensor(tok.encode("open"))
    grads = torch.autograd.grad(pool.likelihood(target, model.spec.vocab), pool.scores)[0]
    model.eval()
    values = {lines[int(i)]: float(x) for i, x in zip(pool.origins, grads, strict=True)}
    if not all((values[line] < 0 if i < 2 else values[line] > 0) for i, line in enumerate(lines)):
        raise RuntimeError("Incorrect first-pool gradient")
    return values


@torch.no_grad()
def timed_memory(model, tok):
    props = [
        "color|blue",
        "size|large",
        "shape|round",
        "owner|ada",
        "weight|light",
        "material|wood",
        "price|low",
        "state|closed",
    ]
    rows = ["button|" + p for p in props]
    output = {}
    saved = None
    for protect in [True, False]:
        settings = dict(protect_keys=protect)
        first = read(model, tok, "button color", book(tok, rows[:1]), **settings)
        state = next(iter(first.banks.values()))
        key = next(iter(state.addresses.values())) if protect else saved
        saved = key
        initial = key @ state.matrix
        series = {}
        for gap in [0, 1, 4, 16]:
            r = read(model, tok, "button color", book(tok, rows, gap=gap), **settings)
            current = key @ next(iter(r.banks.values())).matrix
            series[gap] = dict(
                norm_ratio=float(current.norm() / initial.norm()),
                relative_drift=float((current - initial).norm() / initial.norm()),
                cosine=float(torch.cosine_similarity(current, initial, dim=0)),
                decoded=tok.decode(list(model.decoder.choose(model, r, 8)[0])),
            )
        output["protected" if protect else "unprotected"] = series
    return output


@torch.no_grad()
def scaling(model, tok, sizes=(8, 128, 1024, 4096)):
    report = {}
    for n in sizes:
        data = book(tok, ["item 0|color|blue", *[f"item {i}|color|red" for i in range(1, n)]])
        memory = Memory()
        ms = []
        for _ in range(3):
            start = time.perf_counter()
            r = read(model, tok, "item 0 color", data, memory=memory, grounded=True)
            ms.append(round(1000 * (time.perf_counter() - start), 2))
            if len(memory.current.log) > 64 or len(r.trace[0]["packed"]) > 8:
                raise RuntimeError("Unbounded history")
        if not r.support.accepts(tok.encode("blue")) or not r.support.accepts(model.decoder.choose(model, r, 8)[0]):
            raise RuntimeError(f"Lost exact address in {n} records")
        report[n] = dict(
            cpu_total_ms=ms,
            history=len(memory.current.log),
            warm_hit=r.trace[0]["index_hit"],
            writes=memory.writes,
            answer=tok.decode(list(model.decoder.choose(model, r, 8)[0])),
            support=r.support.reason,
        )
    return report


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


def budgets():
    # No corpus, targets or optimizer involved. Exercise real batch assembly.
    w = Window(tuple([20, 31] + [32] * 511), 1, cues=(20,))
    sources = {k: [w] * n for k, n in MIX.items()}
    arms = matched_arms(sources, 7101, symbols=(46,))
    out = {}
    for key, stream in arms.items():
        _, rows = stream.batch(0, "cpu")
        out[key] = dict(
            steps=len(stream.phases),
            positions=sum(len(x) for x, *_ in rows),
            scored=sum(int((y != -100).sum()) for _, y, _, _ in rows),
            depth=Counter(p.options.rounds for p in stream.phases),
            policies=Counter(p.options.policy for p in stream.phases),
            mix_25_steps=Counter(k for i in range(25) for k, _ in stream.layout(i)),
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "v70", "v71", "v72", "v73", "v74", "v75", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = [getattr(args, f"v7{i}") for i in range(6)]
    before = list(map(digest, paths))
    tok = load(args.tokenizer)
    model = restore(args.v75)
    previous = baseline(args.v74)
    if any(not torch.equal(p, previous.state_dict()[n]) for n, p in model.state_dict().items()):
        raise RuntimeError("Initialization drift")
    del previous
    report = dict(
        schema="v7.5-step-zero",
        parameters=sum(p.numel() for p in model.parameters()),
        sha256=dict(zip([f"v7.{i}" for i in range(6)], before, strict=True)),
        optimizer_updates=0,
        equal_v74_initialization=True,
        budgets=budgets(),
        sessions=sessions(model, tok),
        retrieval=credit(model, tok),
        controls=interventions(model, tok),
        timed=timed_memory(model, tok),
        retention=retention(tok, model),
        scaling=scaling(model, tok),
        gpu=probe(model.cuda()),
    )
    if before != list(map(digest, paths)):
        raise RuntimeError("Changed checkpoint")
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["sessions"], report["scaling"], report["gpu"])


if __name__ == "__main__":
    main()
