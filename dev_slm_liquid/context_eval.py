"""Score frozen context transfers and check a separate, protected bank path."""

from copy import copy

import torch

from dev_slm.eval.generalization import _fingerprint

from .context_attention import LONG, MODES, make
from .context_fit import ARMS, args, restore, start
from .context_play import STEPS, plays
from .context_probe import ALL_SPLITS, FAMILIES, SPLITS, cases, grade
from .context_stop import fit_head, replay
from .nextlat_v49 import digest
from .pass_train import evaluate, save
from .study_efficiency import parent
from .supplied import load
from .v5_memory import battery
from .v5_report import read
from .v5_train import LIMIT, data
from .wheel_eval import predict, score, without_updates
from .wheel_pool import Alternative
from .wheel_probe import PANELS, panel
from .wheel_train import outside
from .wheels import LOOPS


def bank_view(model, original):
    """Request-local module table. Reserve only the pristine Core for bank reads and writes."""
    if model.training or original.training or outside(model) != outside(original):
        raise ValueError("Incompatible bank paths")
    view = copy(model)
    view._modules = view._modules.copy()
    view.core = original.core
    if _fingerprint(view) != _fingerprint(original):
        raise ValueError("Bank weights drifted")
    return view


@torch.inference_mode()
def assess(model, tok, head=None, full=False, splits=SPLITS):
    results = {}
    device = model.embedder.logit_gain.device
    for split in splits:
        for family in FAMILIES:
            rows = cases(family, split)
            ids = torch.tensor([tok.encode(r.prompt) for r in rows], device=device)
            modes = {}
            for d in (1, 2, 4, 8) if full else (LOOPS,):
                _, words, ends = predict(model, ids, d)
                modes[str(d)] = grade(tok, rows, words, ends)
            if full:
                if isinstance(model, Alternative):
                    _, words, ends = predict(model, ids, LOOPS, disable=True)
                    modes["uniform"] = grade(tok, rows, words, ends)
                else:
                    _, words, ends = predict(without_updates(model), ids, LOOPS)
                    modes["zero"] = grade(tok, rows, words, ends)
                _, words, ends = predict(model, ids[:, -3:], LOOPS)
                modes["suffix"] = grade(tok, rows, words, ends)
            if head is not None:
                words, ends, hist = replay(model, head, ids)
                modes["adaptive"] = dict(**grade(tok, rows, words, ends), depths=hist)
            results[f"{split}_{family}"] = modes
    return results


@torch.inference_mode()
def retention(model, tok):
    return {k: len(score(model, tok, panel(k, "audit"), LOOPS)["strict"]) for k in PANELS}


def run(tok, root, wheels, out, seed, arm, held):
    if arm in MODES:
        model, entries, parent_model = make(root, wheels, seed, arm)
        info = read(out / f"{seed}.{arm}.json")
        if info["start"] != _fingerprint(model) or entries != info["entries"]:
            raise ValueError("Wrong attention start")
        model.core.load_state_dict(torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True))
        if _fingerprint(model) != info["fingerprint"]:
            raise ValueError("Wrong attention weights")
        results = assess(
            model.cuda(), tok, full=arm in ("attention", "long", "review"), splits=ALL_SPLITS if arm in LONG else SPLITS
        )
        old = retention(model.cpu(), tok)
        nll = evaluate(model.cuda(), held.cuda(), LOOPS)
        model.cpu()
        if _fingerprint(model) != info["fingerprint"] or _fingerprint(parent_model) != info["initial"]:
            raise ValueError("Evaluation changed weights")
        print(seed, arm, {k: v["4"]["complete"] for k, v in results.items()}, old, flush=True)
        save(
            out / f"{seed}.{arm}.eval.json",
            dict(
                fingerprint=info["fingerprint"], entries=entries, panels=results, held=digest(held), nll=nll, wheels=old
            ),
        )
        return
    model, info = restore(root, wheels, out, seed, arm)
    initial = info["fingerprint"]
    stream = plays(tok, seed)[ARMS[arm][1]]
    if info["stream"] != digest(stream[:STEPS]) or info["calibration"] != digest(stream[STEPS:]):
        raise ValueError("Stream changed")
    head, fp = fit_head(model.cuda(), stream[STEPS:])
    entries = info["entries"] + sum(p.numel() for p in head.parameters())
    if entries > LIMIT:
        raise ValueError("Exceeded 3M")
    with (out / f"{seed}.{arm}.stop.pt").open("xb") as f:
        torch.save(head.state_dict(), f)
    results = assess(model, tok, head.cuda(), full=arm == "transfer")
    print(seed, arm, {k: v["4"]["complete"] for k, v in results.items()}, flush=True)
    nll = evaluate(model, held.cuda(), LOOPS)
    model.cpu()
    checks = {}
    if arm == "transfer":
        checks["exposed"] = battery(model, tok)["checks"]
        original, _ = parent(root, seed)
        view = bank_view(model, original)
        del original
        checks["protected"] = battery(view, tok)["checks"]
        del view
    old = retention(model, tok)
    if _fingerprint(model) != initial:
        raise ValueError("Changed model")
    del model
    if arm == "transfer":
        prior, parent_fp = start(root, wheels, seed, arm)
        if parent_fp != info["start"]:
            raise ValueError("Incorrect parent")
        before = assess(prior.cuda(), tok)
        for k, p in before.items():
            results[k]["prior"] = p["4"]
    record = dict(
        fingerprint=initial,
        policy=fp,
        entries=entries,
        panels=results,
        held=digest(held),
        nll=nll,
        bank=checks,
        wheels=old,
    )
    save(out / f"{seed}.{arm}.eval.json", record)
    print(seed, arm, old, nll, flush=True)


if __name__ == "__main__":
    a = args(evaluate=True, arms=(*ARMS, *MODES))
    tok = load(a.tokenizer)

    held = data(tok, a.cache, "confirm")[1]
    for seed in a.seeds:
        for arm in a.arms:
            run(tok, a.root, a.wheels, a.out, seed, arm, held)
