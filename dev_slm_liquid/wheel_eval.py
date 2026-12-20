"""Replay a trained Core in isolation. Never send the expected answer to the decoder."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .nextlat_v49 import digest
from .pass_train import evaluate, save
from .study_efficiency import parent
from .supplied import load
from .v5_memory import battery
from .v5_train import data
from .wheel_pool import Alternative, create
from .wheel_probe import PANELS, SPLITS, measure, panel
from .wheel_train import isolate, outside
from .wheels import LOOPS, RINGS, stream


def adapted(original, path):
    """Keep one pristine block available for bank sessions without cloning other weights."""
    if original.training:
        raise ValueError("Expected a frozen parent")
    model = copy(original)
    model._modules = model._modules.copy()
    model.core = deepcopy(original.core)
    model.core.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model


def without_updates(model):
    view = copy(model)
    view._parameters = view._parameters.copy()
    view.exit_gate = torch.nn.Parameter(torch.zeros_like(model.exit_gate), requires_grad=False)
    return view


@torch.inference_mode()
def predict(model, ids, loops, disable=False):
    if isinstance(model, Alternative) and not model.training:

        def last(x):
            h = model.forward_hidden(x, num_loops=loops, disable=disable)[0]
            return model.embedder.project_logits(h[:, -1])

        logits = last(ids)
        words = logits.argmax(-1)
        return logits, words, last(torch.cat((ids, words[:, None]), 1)).argmax(-1)
    if model.training or model.frozen_h is not None:
        raise ValueError("Expected isolated neural evaluation")
    # Standard causal forward. No records, event rows, register prompt, pointer or cursor call.
    h, cache, ran = model.forward_hidden(ids, num_loops=loops, use_cache=True)
    logits = model.embedder.project_logits(h[:, -1])
    words = logits.argmax(-1)
    h, _, again = model.forward_hidden(words[:, None], past_cache=cache)
    if ran != loops or again != loops:
        raise ValueError("Wrong prompt or decode depth")
    return logits, words, model.embedder.project_logits(h[:, -1]).argmax(-1)


def score(model, tok, rows, loops, disable=False):
    ids = torch.tensor([tok.encode(r.prompt) for r in rows])
    logits, words, ends = predict(model, ids, loops, disable)
    result = measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok)
    # Post-hoc only. Never constrain generation to the two directions.
    expected = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows])
    other = expected.view(-1, 2).flip(1).flatten()
    idx = torch.arange(len(rows))
    margin = logits[idx, expected] - logits[idx, other]
    result["nll"] = round(F.cross_entropy(logits, expected).item(), 5)
    result["wins"] = int((margin > 0).view(-1, 2).all(1).sum())
    return result


def adjacent(rows):
    # A separate calibration of transfer within the training wheel graph.
    result = []
    for row in rows:
        ring = next(i for i, r in enumerate(RINGS) if row.prompt.split()[-2] in r)
        new = RINGS[(ring - 1) % 4]
        query = row.prompt.split()[-2]
        result.append(
            replace(
                row,
                prompt="".join(row.records) + f" {new[RINGS[ring].index(query)]} then",
                answer=new[RINGS[ring].index(row.answer)],
            )
        )
    return result


@torch.inference_mode()
def run(job):
    tokenizer, root, out, seed, arm, held = job
    tok = load(tokenizer)
    original, initial = parent(root, seed)
    entries = isolate(original)
    pooled = arm.startswith(("pool_", "long_"))
    extended = arm.startswith(("base_", "long_"))
    candidate = arm.rsplit("_", 1)[-1]
    if pooled:
        model, entries = create(original, seed)
        info = json.loads((out / f"{seed}.{arm}.json").read_text())
        if (info["start"], info["initial"], info["stream"], info["entries"]) != (
            _fingerprint(model),
            initial,
            digest(stream(tok, seed, extended)[candidate]),
            entries,
        ):
            raise ValueError("Wrong alternate start or stream")
        model.core.load_state_dict(torch.load(out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True))
        if _fingerprint(model) != info["fingerprint"]:
            raise ValueError("Wrong alternate block")
    elif arm == "parent":
        model = original
    else:
        info = json.loads((out / f"{seed}.{arm}.json").read_text())
        model = adapted(original, out / f"{seed}.{arm}.pt")
        if (
            (info["seed"], info["arm"], info["initial"], info["entries"], info["stream"], info["outside"])
            != (seed, candidate, initial, entries, digest(stream(tok, seed, extended)[candidate]), outside(original))
            or _fingerprint(model) != info["fingerprint"]
            or outside(model) != outside(original)
        ):
            raise ValueError("Unmatched trained block")
    fp = _fingerprint(model)
    results = {}
    for split in (*SPLITS, "audit") if extended else SPLITS:
        for kind in PANELS:
            rows = panel(kind, split)
            scores = {
                str(d): score(model, tok, rows, d) for d in ((1, 2, 4, 8) if arm.endswith("shared") else (LOOPS,))
            }
            if arm.endswith("shared"):
                if split == "audit":
                    scores["parent"] = score(original, tok, rows, LOOPS)
                if pooled:
                    scores["no_pool"] = score(model, tok, rows, LOOPS, disable=True)
                else:
                    scores["zero"] = score(without_updates(model), tok, rows, LOOPS)
                scores["suffix"] = score(model, tok, [replace(r, prompt=r.prompt.split("\n")[-1]) for r in rows], LOOPS)
            scores["adjacent"] = score(model, tok, adjacent(rows), LOOPS)
            results[split + "_" + kind] = scores
    print(seed, arm, [(k, len(p["4"]["pairs"]), p["4"]["wins"]) for k, p in results.items()], flush=True)
    # Bank sessions with the reserved Core are exactly the parent, checked by full fingerprint.
    record = dict(
        fingerprint=fp,
        initial=initial,
        panels=results,
        language=evaluate(model, held, LOOPS),
        held=digest(held),
        bank=None if pooled else battery(model, tok)["checks"],
    )
    if _fingerprint(model) != fp or _fingerprint(original) != initial:
        raise ValueError("Evaluation changed weights")
    save(out / f"{seed}.{arm}.eval.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "parent",
            "independent",
            "shared",
            "pool_shared",
            "pool_independent",
            "base_shared",
            "base_independent",
            "long_shared",
            "long_independent",
        ),
        default=("parent", "independent", "shared"),
    )
    a = p.parse_args()
    held = data(load(a.tokenizer), a.cache, "confirm")[1]
    jobs = [(a.tokenizer, a.root, a.out, s, arm, held) for s in a.seeds for arm in a.arms]
    with ProcessPoolExecutor(min(4, len(jobs))) as pool:
        list(pool.map(run, jobs))
