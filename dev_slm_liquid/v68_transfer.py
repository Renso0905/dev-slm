"""Within reader 1701, test recurrent parameter changes on the other seed's evidence."""

from copy import deepcopy

import torch

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v6 import WIDTHS
from .v63_expand import controls, restore
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_receiver import END, START, arguments, checkpoint, evaluate


@torch.no_grad()
def shifted(recipient, before, after, *, rotate=False):
    """Transfer a change on a copy. Optionally rotate active hidden units by half their width."""
    target = deepcopy(recipient)
    early, late = [m.core.base.state_dict() for m in (before, after)]
    n = WIDTHS["3M"]
    for name, weight in target.core.base.named_parameters():
        if not name.startswith(("step.", "update.")):
            continue
        delta = late[name] - early[name]
        if rotate:
            if name.startswith("step.0."):
                delta[:n] = delta[:n].roll(n // 2, 0)
            elif name == "step.2.weight":
                delta[:, :n] = delta[:, :n].roll(n // 2, 1)
        weight.add_(delta)
    return target


def run(a):
    require(not a.report.exists(), "Existing report")
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    sources = {r["seed"]: r for r in controls(a.rescue)}
    models, initial, records = {}, {}, {}
    for seed in (6301, 6302):
        small = restore(a.root, a.rescue, sources[seed])
        folder = a.replay / str(seed)
        initial[seed] = checkpoint(small, folder, 0).state_dict()
        models[seed] = [checkpoint(small, folder, s).cuda() for s in (START, END)]
    require(
        [k for k, v in initial[6301].items() if not torch.equal(v, initial[6302][k])] == ["core.match.weight"],
        "Unmatched initialization",
    )
    for seed, donor in ((6301, 6302), (6302, 6301)):
        early, late = models[seed]
        other = models[donor]
        candidates = [
            early,
            late,
            shifted(early, *other),
            shifted(early, *other, rotate=True),
            other[1],
        ]
        row = evaluate(candidates, inputs["held"], y, ["0000", "0010", "0020", "0030", "0040"])
        records[seed] = row
        print(seed, {k: (v["D"], v["groups"]) for k, v in row["cells"].items()}, flush=True)
    save(a.report, dict(records=records))


if __name__ == "__main__":
    run(arguments(__doc__))
