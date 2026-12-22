"""Post-hoc residual magnitudes on matched 63-token prefixes, without intervening on predictions."""

from pathlib import Path

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v6_balanced import Balanced6
from .v6_probe import NEW, battery_rows
from .v6_train import parser, stories
from .v61 import ARMS, Gated6
from .wheels import LOOPS

BLOCKS = tuple(k for k in ARMS if k != "wide")


@torch.inference_mode()
def relative_updates(model, ids):
    """Ratio of aggregate RMS values, measured at the final position of each prefix."""
    samples = {"pre": [], "post": []}

    def observe(key):
        def hook(block, args, result):
            x = args[0][:, -1].float()
            delta = result[0][:, -1].float() - x
            gates = getattr(model, "gates", {})
            g = gates[key](x) if key in gates else 1.0
            samples[key].append(torch.stack([v.square().sum() for v in (x, delta, g * delta)]))

        return hook

    pre = model.input_block.register_forward_hook(observe("pre"))
    post = model.output_block.register_forward_hook(observe("post"))
    try:
        for batch in ids.split(32):
            model.forward_hidden(batch, num_loops=LOOPS)
    finally:
        pre.remove()
        post.remove()
    stats = {}
    for key, batches in samples.items():
        x, raw, applied = torch.stack(batches).sum(0).sqrt().tolist()
        stats[key] = dict(raw=round(raw / x, 6), applied=round(applied / x, 6))
    return stats


def run(a):
    tok = load(a.tokenizer)
    reserve = stories(tok, a.cache, reserve=True)[1]["reserve"]
    panels = battery_rows(tok)
    questions = torch.tensor([tok.encode(r.prompt) for k in NEW for r in panels[k]])
    require(questions.shape == (384, 63), "Conditional panel drift")
    inputs = dict(story=reserve[:, :63].cuda(), question=questions.cuda())
    for seed in a.seeds:
        for arm in a.arms:
            if arm == "balanced":
                system = Balanced6.load(a.out / f"{seed}.6M.mixed.pt")
            else:
                system = Gated6.load(a.out / f"{seed}.v61.{arm}.pt")
                require(system.neural.variant == arm, "Wrong residual arm")
            meta = system.metadata()
            model = system.neural.cuda()
            stats = {k: relative_updates(model, ids) for k, ids in inputs.items()}
            model.cpu()
            require(system.metadata() == meta and meta["seed"] == seed, "Changed weights or seed")
            save(
                a.scores / f"{seed}.{arm}.rms.json",
                dict(fingerprint=meta["fingerprint"], reserve=digest(reserve), stats=stats),
            )


if __name__ == "__main__":
    p = parser(arms=BLOCKS)
    p.add_argument("--scores", type=Path, required=True)
    run(p.parse_args())
