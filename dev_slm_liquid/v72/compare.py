"""Matched four-round, two-token development comparison, never a fit or sealed evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from dev_slm_liquid.interaction_probe import complete
from dev_slm_liquid.supplied import load
from dev_slm_liquid.v6_balanced import Balanced6
from dev_slm_liquid.v6_probe import NEW, battery_rows
from dev_slm_liquid.v7.export import restore as v70
from dev_slm_liquid.v62 import Context6
from dev_slm_liquid.v63_expand import controls
from dev_slm_liquid.v63_expand import restore as small
from dev_slm_liquid.v63_gain import path
from dev_slm_liquid.v71.export import restore as v71
from dev_slm_liquid.wheel_eval import predict
from dev_slm_liquid.wheel_probe import measure

from .export import restore as v72


@torch.no_grad()
def greedy(model, x, legacy):
    if legacy:
        _, words, ends = predict(model, x, 4)
        return words.tolist(), ends.tolist()
    words, ends = [], []
    for row in x:
        boundary = len(row) - 1
        first = model(row, boundary)
        w = model.probabilities(first)[-1].argmax()
        second = model(torch.cat((row, w[None])), boundary, cache=first)
        words.append(int(w))
        ends.append(int(model.probabilities(second)[-1].argmax()))
    return words, ends


def summarize(panels):
    def common(key):
        return sorted(set.intersection(*(complete({"pairs": p[key]}) for p in panels)))

    return dict(
        first=sum(p["first"] for p in panels),
        paired=sum(len(p["pairs"]) for p in panels),
        solved=common("pairs"),
        strict=common("strict"),
    )


def evaluate(tok, prepared, model, legacy, device):
    model.to(device).eval()
    panels = []
    for rows, x in prepared:
        words, ends = greedy(model, x, legacy)
        panels.append(measure(rows, words, [t == tok.token_to_id("\n") for t in ends], tok))
    model.cpu()
    return summarize(panels)


def systems(a):
    for seed in (1701, 1702, 1703):
        yield "Balanced", seed, Balanced6.load(a.balanced / f"{seed}.6M.mixed.pt").neural, True
    for row in controls(a.rescue):
        seed = row["seed"]
        yield "v6.3-3M", seed, small(a.readers, a.rescue, row).neural, True
        system = Context6.load(a.expansion / f"{seed}.v63.depth.pt")
        yield "v6.3-6M-gain-0.625", seed, path(system, 5), True
    for label, fn, checkpoint in [("v7.0", v70, a.v70), ("v7.1", v71, a.v71), ("v7.2", v72, a.v72)]:
        model = fn(checkpoint)
        yield label, model.spec.seed, model, False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "balanced", "readers", "rescue", "expansion", "v70", "v71", "v72", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    args = p.parse_args()
    torch.set_num_threads(2)
    tok = load(args.tokenizer)
    rows = battery_rows(tok)
    prepared = [
        (rows[name], torch.tensor([tok.encode(r.prompt) for r in rows[name]], device=args.device)) for name in NEW
    ]
    ids = torch.cat([x for _, x in prepared])
    if ids.shape != (384, 63):
        raise RuntimeError("Unexpected panel size")
    results = {}
    for name, seed, model, legacy in systems(args):
        result = evaluate(tok, prepared, model, legacy, args.device)
        results.setdefault(name, {})[seed] = result
        print(name, seed, result, flush=True)
    report = dict(
        panels=NEW,
        prompt_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        prompts=384,
        groups=12,
        pairs=192,
        passes=4,
        device=args.device,
        optimizer_updates=0,
        setting="FP32 text only, greedy word then newline. Historical trained v6 vs random v7.",
        results=results,
    )
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
