"""Compare interpretation under identical unit reads, independent of each seed's writes."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v63_trace import scalar
from .v65 import encode, score
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_parts import hybrid
from .v68_receiver import START, checkpoint, receiver
from .v68b_eval import CHECKS, arguments, cache, response
from .v68b_train import ARMS, SEEDS


def contrast(gaps, direction):
    """Orient after inference by the previously observed negative-forward convention."""
    signed = -direction * gaps
    return dict(signed=scalar(signed), magnitude=scalar(gaps.abs()), prefers_negative=scalar(signed > 0))


@torch.inference_mode()
def probe(base, model, batches, labels, direction):
    models = [base, model, hybrid(base, model, "first")]
    result = {}
    for name, key in (("first", "0020"), ("full", "1111")):
        gaps = []
        for j, (ids, _, _, early, _) in enumerate(batches):
            states = [early, encode(model, ids, False)] if name == "full" else [early]
            target = labels[96 * j : 96 * (j + 1)]
            unit = torch.ones(len(ids), device=ids.device)
            pair = [score(receiver(models, states, key, t)[0], target) for t in (unit, -unit)]
            gaps.append(response(pair))
        result[name] = contrast(torch.cat(gaps), direction)
    return result


def run(a):
    require(not a.report.exists(), "Existing report")
    panels, y, direction = development_panels(a, read(ARCHIVE))
    x = panels["held"]
    records = {}
    for seed in SEEDS:
        source = next(r for r in controls(a.rescue) if r["seed"] == seed)
        small = restore(a.root, a.rescue, source)
        base = checkpoint(small, a.out / f"{seed}.original", START).cuda()
        cached = cache(base, x)
        start = probe(base, base, cached, y, direction)
        require(start["first"] == start["full"], "Identity drift")
        records[seed] = dict(start=start["full"])
        for arm in ARMS:
            rows = {}
            for step in CHECKS:
                model = checkpoint(small, a.out / f"{seed}.{arm}", step).cuda()
                rows[step] = probe(base, model, cached, y, direction)
            records[seed][arm] = rows
            print(seed, arm, [v["first"]["signed"] for v in rows.values()], flush=True)
    save(a.report, dict(prompts=digest(x.cpu()), records=records))


if __name__ == "__main__":
    run(arguments(__doc__))
