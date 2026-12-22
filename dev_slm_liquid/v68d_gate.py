"""Exploratory endpoint comparison using the fixed v6.7 two-token retrieval intervention."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v65_align_eval import natural
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v65_transplant import transplant
from .v68_panel import panel
from .v68_receiver import checkpoint
from .v68b_eval import arguments
from .v68b_train import LAST
from .v68d_train import jobs


def run(a):
    require(not a.report.exists(), "Existing report")
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    other, labels, _, _ = panel(a)
    require(torch.equal(labels, y), "Target drift")
    sources = {s["seed"]: s for s in controls(a.rescue)}
    panels = {"held": inputs["held"], "reassigned": other.cuda()}
    scores = {}
    for seed, tag in jobs():
        small = restore(a.root, a.rescue, sources[seed])
        key = f"{seed}.{tag}"
        base = checkpoint(small, a.out / key, LAST)
        row = {}
        for name, gain in (("native", 0.0), ("gated", 0.25)):
            model = transplant(base, torch.tensor([0.0, gain, 0.0, 0.0])).cuda()
            row[name] = {k: natural(model, x, y) for k, x in panels.items()}
        print(key, row["native"]["held"]["groups"], row["gated"]["held"]["groups"], flush=True)
        scores[key] = row
    save(a.report, dict(records=scores, prompts=digest(inputs["held"].cpu()), reassigned=digest(other)))


if __name__ == "__main__":
    run(arguments(__doc__))
