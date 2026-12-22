"""Replay standalone v6.1 weights and the two v6 references on shared and reserved panels."""

from pathlib import Path

import torch

from .balance_eval import language, reasoning
from .balance_probe import PRIMARY, extend
from .balance_report import joint
from .context_probe import ALL_SPLITS
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6 import BACA6
from .v6_balanced import Balanced6
from .v6_balanced_eval import restore
from .v6_balanced_train import REFERENCE
from .v6_eval import measure
from .v6_probe import NEW, battery_rows
from .v6_report import validate_row
from .v6_train import parser, stories, streams
from .v61 import ARMS, Gated6
from .v61_train import prepare
from .wheels import LOOPS

BALANCED = Path("reports/bi_liquid_v6_balanced.json")
REFERENCES = ("3M", "6M", "post_half")
ORDERS = tuple(tuple(f"v61_{i}_{k}" for k in PRIMARY) for i in range(8))


def panels(tok):
    rows = battery_rows(tok)
    standard = set(rows)
    # Exclude the additional permutations already used during gate design.
    for i in range(len(ORDERS)):
        split = ALL_SPLITS[i % len(ALL_SPLITS)]
        extend(tok, rows, f"pilot_{i}_", seed=612300 + i, split=split)
        extend(tok, rows, f"v61_{i}_", seed=611000 + i, split=split)

    def encode(names):
        return {k: (rows[k], torch.tensor([tok.encode(r.prompt) for r in rows[k]], device="cuda")) for k in names}

    return encode(sorted(standard)), encode([k for order in ORDERS for k in order])


def reference(a, seed, arm):
    if arm == "3M":
        system = BACA6.load(a.three / f"{seed}.3M.mixed.pt")
        original = read(REFERENCE)["seeds"][str(seed)]["arms"]["3M.mixed"]
    else:
        system = Balanced6.load(a.six / f"{seed}.6M.mixed.pt")
        original = read(BALANCED)["seeds"][str(seed)]["arms"]["mixed"]
    require(system.metadata()["fingerprint"] == original["fingerprint"], "Reference drift")
    if arm == "post_half":
        gated = Gated6.build(system.memory, "half")
        gated.neural.load_state_dict(system.neural.state_dict(), strict=True)
        system = gated
    return system, original


@torch.inference_mode()
def gate_stats(model, reserve, prepared):
    """Observe the final token at matched length. Hooks never alter a gate's output."""
    if not hasattr(model, "gates"):
        return {}
    if "bypass" in model.gates:
        return {"gamma": model.gates["bypass"]["gamma"].item()}
    stats = {}
    sources = dict(story=[reserve[:, :63].cuda()], question=[prepared[k][1] for k in NEW])
    for key, gate in model.gates.items():
        if gate.kind == "half":
            stats[key] = 0.5
        elif gate.kind == "scalar":
            stats[key] = gate.bias.sigmoid().item()
        else:
            stats[key] = {}
            values = []
            handle = gate.register_forward_hook(lambda m, args, out: values.append(out[:, -1, 0]))
            try:
                for label, batches in sources.items():
                    values.clear()
                    for ids in batches:
                        model.forward_hidden(ids, num_loops=LOOPS)
                    g = torch.cat(values)
                    stats[key][label] = dict(mean=g.mean().item(), sd=g.std(correction=0).item())
            finally:
                handle.remove()
    return stats


def evaluate(a, seed, arm, raw, tok, held, reserve, prepared, extra):
    if arm in REFERENCES:
        system, original = reference(a, seed, arm)
        fit = {"source_fingerprint": original["fingerprint"], "entries": original["entries"]}
    else:
        system, fit = restore(a, seed, *prepare(a, seed, arm, raw))
    meta = system.metadata()
    result = measure(f"{seed}.{arm}", system, tok, held, prepared)
    validate_row(result)
    if arm in ("3M", "6M"):
        require(all(v == original[k] for k, v in result.items() if k != "held"), "Published scores changed")
    model = system.neural.cuda()
    checks = language(model, reserve.cuda())
    scores = dict(panels=reasoning(model, tok, extra))
    orders = {metric: [sorted(joint(scores, names, metric)) for names in ORDERS] for metric in ("solved", "exact")}
    gates = gate_stats(model, reserve, prepared)
    model.cpu()
    require(system.metadata() == meta, "Diagnostic changed checkpoint")
    return {**fit, **result, "reserve": checks, "orders": orders, "gates": gates}


def run(a):
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache, reserve=True)
    reserve = held.pop("reserve")
    old = read(REFERENCE)
    require(digest(text) == old["story_pool"] and {k: digest(t) for k, t in held.items()} == old["held"], "Data drift")
    prepared, extra = panels(tok)
    hashes = dict(reserve=digest(reserve), orders=digest(torch.cat([x.cpu() for _, x in extra.values()])))
    a.scores.mkdir(exist_ok=True, parents=True)
    for seed in a.seeds:
        raw = streams(tok, seed, text)["mixed"]
        for arm in a.arms:
            path = a.scores / f"{seed}.{arm}.json"
            require(not path.exists(), "Score file exists")
            row = evaluate(a, seed, arm, raw, tok, held, reserve, prepared, extra)
            save(path, dict(seed=seed, name=arm, hashes=hashes, row=row))


if __name__ == "__main__":
    p = parser(arms=(*REFERENCES, *ARMS))
    for name in ("three", "six", "scores"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
