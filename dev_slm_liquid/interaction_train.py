"""Matched forward practice after #90. No probe records or scores enter the loss."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_attention import make
from .context_fit import fit
from .context_play import BATCH, FIRST, MOVES, SECOND, STEPS, WIDTH, plays, rehearsal
from .nextlat_v49 import digest
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v5_train import LIMIT
from .wheels import symbols

ARMS = ("single", "exception", "agreement", "shuffled")
START = "review"
POSITIONS = STEPS * BATCH * (WIDTH - 1)


def streams(tok, seed):
    """Exchange outcomes between opposite twins. Keep both full observations per position."""
    raw = plays(tok, seed + 65001, STEPS)
    common = raw["coherent"]
    common[2::3] = rehearsal(tok, seed + 65001)[: STEPS // 3]
    variants = {arm: common.clone() for arm in ARMS}
    variants["shuffled"][1::3] = raw["null"][1::3]
    rings, _, _ = symbols(tok)
    # Each twin has the same starts and cues. Find the orientation of its first member.
    twins = common[1::3].reshape(-1, 2, MOVES, 5)
    x, a, b, y, _ = twins[:, 0].unbind(-1)
    successor = rings.roll(-1, dims=1).flatten()
    forward = successor[(x[..., None] == rings.flatten()).long().argmax(-1)] == y
    hi = a == tok.encode(" " + FIRST[1])[0]
    late = b == tok.encode(" " + SECOND[1])[0]
    cell = hi.long() * 2 + late.long()
    gen = torch.Generator().manual_seed(seed + 90645)
    rare = torch.randint(4, (len(twins), 1), generator=gen)
    polarity = torch.randint(2, rare.shape, generator=gen).bool()
    for name, mask in (("agreement", hi == late), ("exception", cell == rare)):
        swap = (mask ^ polarity) != forward
        oriented = torch.where(swap[:, None, :, None], twins.flip(1), twins)
        variants[name][1::3] = oriented.view(-1, BATCH, WIDTH)
    return variants


def verify_streams(rows):
    if set(rows) != set(ARMS):
        raise ValueError("Incomplete matched arms")
    shape = (STEPS, BATCH // 2, 2, MOVES, 5)
    main = rows["single"].view(shape)
    middle = main[1::3]
    for other in rows.values():
        other = other.view(shape)
        if any(not torch.equal(main[i::3], other[i::3]) for i in (0, 2)):
            raise ValueError("Changed shared practice")
        candidate = other[1::3]
        if not torch.equal(candidate[..., :3], middle[..., :3]) or not torch.equal(
            candidate.sort(2).values, middle.sort(2).values
        ):
            raise ValueError("Changed moves or positions")
    if len({digest(s) for s in rows.values()}) != len(ARMS):
        raise ValueError("Duplicate training stream")


def start(root, wheels, previous, seed):
    model, entries, parent = make(root, wheels, seed, START)
    pin = read(Path("reports/bi_liquid_context_transfer.json"))["seeds"][str(seed)]["arms"][START]
    path = previous / f"{seed}.{START}.pt"
    model.core.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if _fingerprint(model) != pin["fingerprint"] or entries + 4641 != pin["entries"] or entries > LIMIT:
        raise ValueError("Expected the pinned rehearsal checkpoint without its stopping head")
    if any(p.requires_grad != n.startswith("core.") for n, p in model.named_parameters()):
        raise ValueError("Only the Core can learn")
    return model, entries, parent


def train(a):
    tok = load(a.tokenizer)
    print(torch.__version__, torch.cuda.get_device_name(), POSITIONS, flush=True)
    for j, seed in enumerate(a.seeds):
        rows = streams(tok, seed)
        verify_streams(rows)
        for name in a.arms[j:] + a.arms[:j]:
            model, entries, parent = start(a.root, a.wheels, a.previous, seed)
            before, initial = _fingerprint(model), _fingerprint(parent)
            print(seed, name, entries, flush=True)
            stats = fit(model.cuda(), rows[name].cuda())
            model.cpu()
            fp = _fingerprint(model)
            if fp == before or _fingerprint(parent) != initial:
                raise ValueError("Unexpected update scope")
            with (a.out / f"{seed}.{name}.pt").open("xb") as f:
                torch.save(model.core.state_dict(), f)
            save(
                a.out / f"{seed}.{name}.json",
                dict(
                    seed=seed,
                    arm=name,
                    entries=entries,
                    start=before,
                    parent=initial,
                    fingerprint=fp,
                    stream=digest(rows[name]),
                    **stats,
                ),
            )
            print(seed, name, stats["seconds"], flush=True)


def args(evaluation=False):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "wheels", "previous", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    if evaluation:
        p.add_argument("--cache", required=True, type=Path)
        p.add_argument("--dest", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


if __name__ == "__main__":
    train(args())
