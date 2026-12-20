"""Paired frozen backbone comparisons and controlled private write interventions for #60."""

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .binding import V418
from .buttons_v41 import question, twins
from .contexts import Bank
from .fork_a_health import greedy
from .model import scratch
from .probe_buttons_v41 import score
from .scan import cue_key, evidence
from .score_v413 import N
from .score_v414 import capacity, memory
from .study_v412 import SEEDS, restore
from .supplied import load

ARMS = ("specific", "v417", "v418")


def reader(root, arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown reader or seed")
    source = "v415" if arm == "specific" else "v417"
    model, stats = restore(root / str(seed) / f"{source}.pt")
    prior = json.loads(Path("reports/bi_liquid_v417.json").read_text())
    if source == "v415":
        prior = json.loads(Path("reports/bi_liquid_v416.json").read_text())
    if (
        stats["arm"] != source
        or stats["seed"] != seed
        or stats["fingerprint"] != prior["runs"][f"{seed}_{source}"]["fingerprint"]
        or stats["stream"] != prior["stream"]
        or any(stats[k] != prior["schedule"][k] for k in ("steps", "size", "counts", "loops", "tokenizer"))
    ):
        raise ValueError("Incompatible snapshot or stream")
    if arm == "specific":
        model.cell.binding.walk.control = "specific"
    elif arm == "v418":
        updated = scratch("BACA", seed=seed, gain=0.125, design=V418())
        updated.load_state_dict(model.state_dict(), strict=True)
        model = updated
    if _fingerprint(model) != stats["fingerprint"] or model.counts()["inference_total"] != stats["parameters"]:
        raise ValueError("Backbone changed")
    return model.eval(), stats


@torch.inference_mode()
def stress(model, tok, n=N):
    """Noisy observations and successive reversals on a disjoint development index block."""
    trials = [r for i in range(18000, 18000 + n) for r in twins(i, "development")]
    groups = {k: [] for k in ("noise", "recover", "reverse_order", "reverse_twice", "repeat")}

    @lru_cache(None)
    def encode(r):
        ids, event = r.encode(tok, "event")
        cue = tuple(i for i in ids[: event.cue_end] if i >= 16)
        x = torch.tensor(ids)
        h = model.forward_prelude_hidden(x[None])[0].float()
        return evidence(model.cell, event, h[x >= 16], cue, cue_key(model, cue))

    def write(bank, reading):
        item = encode(reading)
        bank.observe(model.cell, replace(item, event=replace(item.event, uid=str(bank.cursor))))

    for row in trials:
        bank = Bank(row.scope)
        for r in row.history:
            write(bank, r)
        first = encode(row.history[0])
        prompt = question(row, True)
        inverse = tuple(replace(r, lit=not r.lit) for r in row.history)
        plans = dict(
            noise=inverse[:1],
            recover=(inverse[0], row.history[0]),
            reverse_order=inverse[::-1],
            reverse_twice=inverse + row.history,
            repeat=row.history * 3,
        )
        for k, plan in plans.items():
            branch = bank.fork()
            for r in plan:
                write(branch, r)
            groups[k].append(branch.read_prompt(first.key, first.cue, prompt, soft=True)[1])

    out = {}
    for k, states in groups.items():
        questions = trials if k != "reverse_order" else [trials[j ^ 1] for j in range(len(trials))]
        pred = []
        for i in range(0, len(states), 32):
            prompts = [question(r, True) for r in questions[i : i + 32]]
            pred.append(greedy(model, tok, prompts, torch.stack(states[i : i + 32])))
        _, hits = score(tok, questions, torch.cat(pred))
        out[k] = int(hits.view(-1, 2).all(1).sum())
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    tok = load(args.tokenizer)
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        dest = args.out / f"{seed}_{args.arm}.memory"
        if dest.exists():
            continue
        model, stats = reader(args.root, args.arm, seed)
        result = dict(
            seed=seed,
            arm=args.arm,
            fingerprint=stats["fingerprint"],
            memory=memory(model, tok),
            capacity=capacity(model, tok),
            stress=stress(model, tok),
        )
        if _fingerprint(model) != stats["fingerprint"]:
            raise ValueError("Modified weights")
        print(result, flush=True)
        with dest.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False)
