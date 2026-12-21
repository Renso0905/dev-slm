"""Exploratory subdivision of the 6302 recurrent exchange on the original development panel."""

from collections import defaultdict
from copy import deepcopy

import torch

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v65 import encode, readout, score
from .v65_evidence import counts, development_panels
from .v65_panels import routes
from .v65_seed import ARCHIVE, FOCUS
from .v68_receiver import END, START, arguments, checkpoint, receiver

PARTS = ("h", "f", "fc", "bias", "first", "second", "norm", "all")


@torch.no_grad()
def hybrid(base, donor, part):
    require(part in PARTS, "Unknown part")
    m = deepcopy(base)
    a, b = m.core.base, donor.core.base
    if part in ("first", "all"):
        a.step[0].load_state_dict(b.step[0].state_dict())
    if part in ("second", "all"):
        a.step[2].load_state_dict(b.step[2].state_dict())
    if part in ("norm", "all"):
        a.update.load_state_dict(b.update.state_dict())
    if part == "bias":
        a.step[0].bias.copy_(b.step[0].bias)
    if part in ("h", "f", "fc"):
        index = PARTS.index(part)
        a.step[0].weight.chunk(3, 1)[index].copy_(b.step[0].weight.chunk(3, 1)[index])
    return m


@torch.inference_mode()
def study(models, x, y):
    blocks = {(i, part): hybrid(models[i], models[1 - i], part) for i in range(2) for part in PARTS}
    rows = defaultdict(list)
    for j in range(0, len(y), 96):
        sl = slice(j, j + 96)
        states = [encode(m, x[sl], False) for m in models]
        mask = torch.zeros_like(states[0][3])
        mask[:, 3:60:5] = routes(x[sl])[0] / 3
        for source, state in enumerate(states):
            c = readout(state[2], mask)
            for (i, part), m in blocks.items():
                key = "0020" if i == 0 else "1121"
                scores = []
                for signal in (c, -c):
                    logits = receiver([*models, m], states, key, signal)[0]
                    if part == "all":
                        expected = receiver(models, states, "0010" if i == 0 else "1101", signal)[0]
                        require(torch.equal(logits, expected), "Whole block mismatch")
                    scores.append(score(logits, y[sl]))
                pos, neg = scores
                rows[f"{source}.{i}.{part}"].append(torch.stack((pos[:, 0], (pos[:, 2] - neg[:, 2]) / 2), 1))
    result = {}
    for key, batches in rows.items():
        hits, margin = torch.cat(batches).T
        result[key] = dict(**counts(hits.bool()), D=round(margin.mean().item(), 7))
    return result


def run(a):
    require(not a.report.exists(), "Existing report")
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    source = next(r for r in controls(a.rescue) if r["seed"] == FOCUS)
    small = restore(a.root, a.rescue, source)
    models = [checkpoint(small, a.replay / str(FOCUS), s).cuda() for s in (START, END)]
    rows = study(models, inputs["held"], y)
    print({k: v["D"] for k, v in rows.items()})
    save(a.report, dict(seed=FOCUS, records=rows))


if __name__ == "__main__":
    run(arguments(__doc__))
