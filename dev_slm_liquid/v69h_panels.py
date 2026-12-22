"""Shared question families with five independent display shuffles and four frequency cells."""

from random import Random

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v65_panels import routes, twin
from .v69d_panels import panels as old_panels
from .v69d_rules import design as old_plan
from .v69g_panels import audit as audit_base
from .v69g_panels import generate, plan_e, plan_f, questions_e, questions_f
from .v69g_rules import design as plan_g
from .wheels import symbols

SKEW = ("411", "141", "114")
CELLS = ("222", *SKEW)


def skeleton(x):
    return {tuple(row) for row in torch.cat([x[:, 0:60:5], x[:, 3:60:5], x[:, 60:61]], 1).tolist()}


def shuffled(base, seeds, known):
    """Reject only old cue-stripped questions and repeated displays, before scoring."""
    # Use the same order across the four assignments and opposite plays.
    raw = {c: base[c].view(1200, 2, 63).tolist() for c in CELLS}
    used = [set() for _ in range(1200)]
    data, perms, retries = {}, {}, {}
    for name, seed in seeds.items():
        rng = Random(seed)
        orders = []
        skipped = 0
        for i in range(1200):
            for _ in range(100):
                perm = rng.sample(range(12), 12)
                keys = [
                    tuple([x[5 * j] for j in perm] + [x[5 * j + 3] for j in perm] + [x[60]])
                    for c in CELLS
                    for x in raw[c][i]
                ]
                if not any(k in known or k in used[i] for k in keys):
                    used[i].update(keys)
                    orders.append(perm)
                    break
                skipped += 1
            else:
                raise ValueError("No valid permutation")
        index = torch.tensor(orders).repeat_interleave(2, 0)
        data[name] = {}
        for c in CELLS:
            x = base[c]
            moves = x[:, :60].reshape(-1, 12, 5)
            changed = moves.gather(1, index[:, :, None].expand_as(moves))
            data[name][c] = torch.cat((changed.flatten(1), x[:, 60:]), 1)
        perms[name] = index
        retries[name] = skipped
    return data, perms, retries


def audit(data, base, perms, known):
    for name, panels in data.items():
        order = perms[name]
        require((order.sort(1).values == torch.arange(12)).all() and torch.equal(order, twin(order)), "Unpaired orders")
        reverse = order.argsort(1)[:, :, None].expand(-1, -1, 5)
        for c, x in panels.items():
            restored = x[:, :60].reshape(-1, 12, 5).gather(1, reverse).flatten(1)
            require(
                torch.equal(restored, base[c][:, :60]) and torch.equal(x[:, 60:], base[c][:, 60:]), "Question drift"
            )
            require(torch.equal(routes(x)[0], routes(panels["222"])[0]), "Location drift")
            require(skeleton(x).isdisjoint(known), "Reused question")
    require(
        len(torch.unique(torch.cat([v for p in data.values() for v in p.values()]), dim=0)) == 48000, "Repeated prompt"
    )


def panels(a, s, *, exclude=()):
    old = old_plan()
    d, _, h = old_panels(a, old["seeds"])
    require(h == old["panel"], "Vocabulary drift")
    held = d["held"][:, -2:].unique()
    rings, _, stop = symbols(load(a.tokenizer))
    args = (rings.tolist(), stop, held.tolist())
    known = skeleton(d["held"])
    for x in exclude:
        known.update(skeleton(x))
    for builder, prior in ((questions_e, plan_e()), (questions_f, plan_f()), (generate, plan_g())):
        extras = [prior["draw_seed"]] if builder is generate else []
        past = builder(*args, prior["seed"], *extras)[0]
        for k, x in past.items():
            require(digest(x) == prior["panel"]["prompts"][k], "Prior panel drift")
            known.update(skeleton(x))
    base, y, rank = generate(*args, s["seed"], s["draw_seed"])
    audit_base(base, y, rank, rings, stop, held)
    data, perms, retries = shuffled(base, s["orders"], known)
    audit(data, base, perms, known)
    hashes = dict(
        labels=digest(y),
        permutations={k: digest(v) for k, v in perms.items()},
        redraws=retries,
        prompts={k: {c: digest(x) for c, x in p.items()} for k, p in data.items()},
    )
    return data, y, hashes
