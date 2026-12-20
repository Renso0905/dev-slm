"""Forward observations for cross-format practice. No adapters or input rewriting at inference."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_fit import fit
from .context_play import BATCH, FIRST, MOVES, SECOND, STEPS
from .interaction_train import POSITIONS, start, streams
from .nextlat_v49 import digest
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v5_train import LIMIT
from .wheels import symbols

ARMS = ("fixed", "separate", "mixed", "shuffled")
ORDERS = ("XAB", "XBA", "AXB", "ABX")
FOLLOWUP = ("positions", "positions_null")
ALTERNATE = ("XAB", "XBA", "BXA", "ABX")
ALT_A = ("high", "low")
ALT_B = ("light", "dark")
OFFSET = 320000


def assignments(n, seed):
    """Each conditional batch has 16 twins. Assign each of the 16 slots once per move."""
    gen = torch.Generator().manual_seed(seed + OFFSET)
    ids = torch.rand(n, BATCH // 2, MOVES, generator=gen).argsort(1)
    return ids[:, :, :1].expand_as(ids), ids


def render(tok, rows, ids, orders=ORDERS):
    rings, _, stop = symbols(tok)
    words = [tok.encode(" " + w) for w in (*FIRST, *SECOND, *ALT_A, *ALT_B)]
    if any(len(x) != 1 for x in words) or len({*rings.flatten().tolist(), stop, *(x[0] for x in words)}) != 21:
        raise ValueError("Expected distinct atomic words")
    a, b, alt_a, alt_b = torch.tensor(words).view(4, 2)
    data = rows.reshape(len(rows), BATCH // 2, 2, MOVES, 5).clone()
    x, left, right = data[..., :3].unbind(-1)
    slot = ids.unsqueeze(2)
    # Two original vocabulary slots per order and one for each single-axis replacement.
    left = torch.where(slot % 4 == 2, alt_a[(left == a[1]).long()], left)
    right = torch.where(slot % 4 == 3, alt_b[(right == b[1]).long()], right)
    order = torch.tensor([["XAB".index(c) for c in template] for template in orders])[slot // 4]
    data[..., :3] = torch.stack((x, left, right), -1).gather(-1, order.expand(-1, -1, 2, -1, -1))
    return data.view_as(rows)


def practice(tok, seed):
    fixed = streams(tok, seed + OFFSET)["agreement"]
    varied = torch.arange(STEPS) % 3 != 2
    raw = fixed[varied]
    separate, mixed = assignments(len(raw), seed)
    result = {"fixed": fixed}
    for name, slots in (("separate", separate), ("mixed", mixed)):
        result[name] = fixed.clone()
        result[name][varied] = render(tok, raw, slots)
    gen = torch.Generator().manual_seed(seed + OFFSET + 1)
    twin = result["mixed"][varied].view(-1, 2, MOVES, 5)
    swap = torch.randint(2, (len(twin), 1, MOVES, 1), generator=gen).bool()
    result["shuffled"] = fixed.clone()
    result["shuffled"][varied] = torch.where(swap, twin.flip(1), twin).view_as(raw)
    # Post-hoc position coverage comparison. Reuse the identical slot and shuffle draws.
    alt = render(tok, raw, mixed, ALTERNATE)
    twin = alt.view(-1, 2, MOVES, 5)
    for key, data in zip(FOLLOWUP, (alt, torch.where(swap, twin.flip(1), twin).view_as(raw)), strict=True):
        result[key] = fixed.clone()
        result[key][varied] = data
    return result


def restore(a, seed):
    model, entries, parent = start(a.root, a.wheels, a.previous, seed)
    pin = read(Path("reports/bi_liquid_interactions.json"))["seeds"][str(seed)]["arms"]["agreement"]
    model.core.load_state_dict(
        torch.load(a.interactions / f"{seed}.agreement.pt", map_location="cpu", weights_only=True)
    )
    if _fingerprint(model) != pin["fingerprint"] or entries != pin["entries"] or entries > LIMIT:
        raise ValueError("Wrong agreement checkpoint")
    return model, entries, parent


def args(evaluate=False):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "previous", "interactions", "out"):
        p.add_argument(name, type=Path)
    if evaluate:
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--dest", type=Path, required=True)
    else:
        p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
        p.add_argument("--arms", nargs="+", choices=(*ARMS, *FOLLOWUP), default=(*ARMS, *FOLLOWUP))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def train(a):
    tok = load(a.tokenizer)
    print(torch.__version__, torch.cuda.get_device_name(), POSITIONS, flush=True)
    for j, seed in enumerate(a.seeds):
        rows = practice(tok, seed)
        for arm in a.arms[j:] + a.arms[:j]:
            model, entries, parent = restore(a, seed)
            before, initial = _fingerprint(model), _fingerprint(parent)
            print(seed, arm, entries, flush=True)
            stats = fit(model.cuda(), rows[arm].cuda())
            model.cpu()
            fp = _fingerprint(model)
            if fp == before or _fingerprint(parent) != initial:
                raise ValueError("Unexpected update scope")
            with (a.out / f"{seed}.{arm}.pt").open("xb") as f:
                torch.save(model.core.state_dict(), f)
            save(
                a.out / f"{seed}.{arm}.json",
                dict(
                    seed=seed,
                    arm=arm,
                    entries=entries,
                    start=before,
                    parent=initial,
                    fingerprint=fp,
                    stream=digest(rows[arm]),
                    **stats,
                ),
            )
            print(seed, arm, stats["seconds"], flush=True)


if __name__ == "__main__":
    train(args())
