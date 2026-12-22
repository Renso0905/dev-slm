"""Post-hoc analysis of the 6301 transition after switching the stream at update 960."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v63_expand import controls, restore
from .v64_curriculum import cues
from .v65_evidence import development_panels, measure
from .v65_seed import ARCHIVE, directions, rearrange
from .v65_suffix_check import reserve
from .v68_parts import study
from .v68_receiver import checkpoint, evaluate
from .v68b_eval import arguments, assess, cache
from .v68b_train import LAST
from .v68d_replay import FORK, LEFT, RIGHT, SEED
from .wheels import symbols

ORDER = 680401


def run(a):
    require(not a.report.exists(), "Existing report")
    inputs, y, d = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    tok = load(a.tokenizer)
    words = reserve(tok, stories(tok, a.cache, confirmation=True)[0])[2]
    _, extra = rearrange(inputs["familiar"].cpu(), cues(tok)[:4], words, seed=ORDER)
    require(
        torch.equal(directions(extra, symbols(tok)[0]), d.cpu())
        and not (extra == y.cpu()[:, None]).any()
        and len(torch.unique(extra, dim=0)) == len(y),
        "Unmatched panel",
    )
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    folder = a.out / "confirm"
    expected = read(a.out / f"{SEED}.{FORK}" / "scores.json")["trace"]
    base = checkpoint(small, folder, LEFT).cuda()
    cached = cache(base, x)
    fine = {}
    for t in range(LEFT, RIGHT + 1, 4):
        model = checkpoint(small, folder, t).cuda()
        row = assess(base, model, cached, y, d, detail=t == RIGHT)
        if t in (LEFT, RIGHT):
            require(
                all(row[k] == expected[str(t)][k] for k in ("D", "native", "corrected", "aligned")), "Boundary drift"
            )
        fine[t] = row
        if t % 16 == 0:
            print(t, row["D"], row["first"], row["aligned"], row["corrected"]["groups"], flush=True)
    transition = [base, checkpoint(small, folder, RIGHT).cuda()]
    swaps = evaluate(transition, x, y, ["0000", "0010", "1101", "1111"])["cells"]
    parts = study(transition, x, y)
    require(
        swaps["0.0010"]["D"] == fine[RIGHT]["recurrence"] and parts["0.0.first"]["D"] == fine[RIGHT]["first"],
        "Transition mismatch",
    )
    current = checkpoint(small, folder, LAST).cuda()
    baseline = measure(current, x, y, d, True)
    for k in ("corrected", "aligned", "reversed"):
        require(baseline[k] == expected[str(LAST)][k], "Replay drift")
    require(baseline["natural"] == expected[str(LAST)]["native"], "Native drift")
    neighbor = checkpoint(small, a.out / f"{SEED}.1152", LAST).cuda()
    cross = evaluate([neighbor, current], x, y, ["0000", "0010", "1101", "1111"])["cells"]
    panels = {name: measure(m, extra.cuda(), y, d, True) for name, m in (("960", current), ("1152", neighbor))}
    print("Extra panel", [(k, v["corrected"]) for k, v in panels.items()], flush=True)
    save(
        a.report,
        dict(
            seed=SEED,
            fork=FORK,
            order=ORDER,
            prompts=digest(x.cpu()),
            extra=digest(extra),
            fine=fine,
            swaps=swaps,
            parts=parts,
            end=baseline,
            cross=cross,
            panels=panels,
        ),
    )


if __name__ == "__main__":
    run(arguments(__doc__))
