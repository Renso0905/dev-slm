"""Measure v6 development scores, evidence use and independent v6.2 confirmation panels."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .balance_eval import language, reasoning
from .balance_probe import PRIMARY, extend, fresh
from .balance_report import joint
from .context_probe import ALL_SPLITS
from .format_probe import LEXICONS
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced_eval import restore
from .v6_balanced_train import REFERENCE
from .v6_eval import measure
from .v6_probe import NEW, battery_rows
from .v6_report import validate_row
from .v6_train import parser, start, stories, streams
from .v61 import Gated6
from .v61_eval import REFERENCES, reference
from .v62 import ARMS, BASE, ContextCore
from .v62_train import prepare
from .wheels import LOOPS

HISTORY = Path("reports/bi_liquid_v61.json")
REFS = (*REFERENCES, "output")
ORDERS = tuple(tuple(f"v62_{i}_{k}" for k in PRIMARY) for i in range(8))


def confirmation_rows(tok, standard):
    rows = standard.copy()
    # Include prior diagnostics in the duplicate checks, then score only the new rows.
    for i in range(len(ORDERS)):
        split = ALL_SPLITS[i % len(ALL_SPLITS)]
        for seed in (612300, 611000):
            for key in PRIMARY:
                rows[f"{seed + i}_{key}"] = fresh(key, seed=seed + i, split=split)
        extend(tok, rows, f"v62_{i}_", seed=621000 + i, split=split)
    return {k: rows[k] for order in ORDERS for k in order}


def matching_outcomes(rows):
    def cues(line):
        _, a, b, *_ = line.split()
        return next((aa.index(a), bb.index(b)) for aa, bb in LEXICONS if a in aa and b in bb)

    masks = []
    for row in rows:
        *moves, question = row.prompt.splitlines()
        masks.append([cues(move) == cues(question) for move in moves])
    mask = torch.tensor(masks)
    require(mask.shape == (96, 12) and bool((mask.sum(1) == 3).all()), "Unexpected cue layout")
    return mask


@torch.inference_mode()
def diagnose(model, tok, prepared):
    """Only the evaluator sees expected answers. No label is used in a model call."""
    correct = opposite = 0
    matches = {}
    for key in NEW:
        rows, ids = prepared[key]
        mask = matching_outcomes(rows).to(ids.device)
        saved = []
        handle = model.core.register_forward_pre_hook(lambda m, args: saved.append(args[0]))
        try:
            h = model.forward_hidden(ids, num_loops=LOOPS)[0]
        finally:
            handle.remove()
        word = model.embedder.project_logits(h[:, -1]).argmax(-1)
        target = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows], device=ids.device)
        correct += int((word == target).sum())
        opposite += int((word == target.view(-1, 2).flip(1).flatten()).sum())

        def trace(depth, weights):
            positions = weights[:, -1, 3:60:5]
            matches.setdefault(str(depth), []).append((positions * mask).sum(-1))

        if isinstance(model.core, ContextCore):
            model.core(saved[0], LOOPS, trace=trace)
        else:
            # Reconstruct the original shifted-key distribution at the last query.
            values = []
            hook = model.core.match.register_forward_hook(lambda m, args, out: values.append(out))
            try:
                model.core(saved[0], LOOPS)
            finally:
                hook.remove()
            q = F.normalize(values[0].float(), dim=-1)
            k = F.pad(q[:, :-1], (0, 0, 1, 0))
            trace(1, (6 * (q[:, -1:] @ k.mT)).softmax(-1))
    mass = {d: round(torch.cat(v).mean().item(), 6) for d, v in matches.items()}
    return dict(correct=correct, opposite=opposite, other=384 - correct - opposite, mass=mass)


def endpoint(a, seed, arm, raw):
    if arm in REFS:
        if arm == "output":
            system = Gated6.load(a.gates / f"{seed}.v61.output.pt")
        else:
            system, _ = reference(a, seed, arm)
        old = read(HISTORY)["seeds"][str(seed)][arm]
        require(system.metadata()["fingerprint"] == old["fingerprint"], "Wrong v6 reference")
        return system, dict(entries=old["entries"])
    return restore(a, seed, *prepare(a, seed, arm, raw))


def run(a):
    tok = load(a.tokenizer)
    if a.confirm:
        selection = read(a.scores / "selection.json")
        require(all(k in (*REFS, *BASE, selection["selected"] + "_output") for k in a.arms), "Unselected arm")
    text, held = stories(tok, a.cache, confirmation=a.confirm)
    sixth = held.pop("confirmation", None)
    old = read(REFERENCE)
    require(digest(text) == old["story_pool"] and {k: digest(t) for k, t in held.items()} == old["held"], "Data drift")
    rows = battery_rows(tok)
    if a.confirm:
        rows = confirmation_rows(tok, rows)
    prepared = {
        k: (panel, torch.tensor([tok.encode(r.prompt) for r in panel], device="cuda")) for k, panel in rows.items()
    }
    if a.confirm:
        hashes = dict(story=digest(sixth), orders=digest(torch.cat([x.cpu() for _, x in prepared.values()])))
    a.scores.mkdir(exist_ok=True, parents=True)
    for seed in a.seeds:
        raw = streams(tok, seed, text)["mixed"]
        if not a.confirm and "3M" in a.arms:
            prior = start(a, seed, "3M", None).neural
            save(a.scores / f"{seed}.prior.json", diagnose(prior.cuda(), tok, prepared))
            prior.cpu()
        for arm in a.arms:
            name = f"{seed}.{arm}"
            system, fit = endpoint(a, seed, arm, raw)
            original = system.metadata()
            if a.confirm:
                model = system.neural.cuda()
                reserved = language(model, sixth.cuda())
                results = dict(panels=reasoning(model, tok, prepared))
                orders = {k: [sorted(joint(results, ks, k)) for ks in ORDERS] for k in ("solved", "exact")}
                model.cpu()
                data = dict(reserve=reserved, orders=orders, hashes=hashes, fingerprint=original["fingerprint"])
                print(name, reserved["correct"], sum(map(len, orders["solved"])), flush=True)
                name += ".confirm"
            else:
                row = measure(name, system, tok, held, prepared)
                validate_row(row)
                diagnostic = diagnose(system.neural.cuda(), tok, prepared)
                system.neural.cpu()
                require(diagnostic["correct"] == sum(row["panels"][k]["4"][0] for k in NEW), "Decode drift")
                data = {**fit, **row, "diagnostic": diagnostic}
            require(system.metadata() == original, "Evaluation changed weights")
            save(a.scores / f"{name}.json", dict(seed=seed, name=arm, row=data))


if __name__ == "__main__":
    p = parser(arms=(*REFS, *ARMS), default_arms=BASE)
    for name in ("three", "six", "gates", "scores"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--confirm", action="store_true")
    run(p.parse_args())
