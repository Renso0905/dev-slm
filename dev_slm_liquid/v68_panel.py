"""Repeat the recurrent contrast with previously unused cue assignments and display orders."""

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v63_expand import PLAN, controls, restore
from .v64_curriculum import cues, ranked_words
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE, directions, rearrange
from .v65_suffix_check import reserve
from .v66_eval import unseen
from .v68_receiver import EARLY, END, LATE, START, arguments, checkpoint, evaluate
from .wheels import symbols

ASSIGNMENT = 6801


def panel(a):
    tok = load(a.tokenizer)
    text = stories(tok, a.cache, confirmation=True)[0]
    ranked = ranked_words(tok, text)
    pools = reserve(tok, text)
    pool = unseen(ranked, *pools)
    used = torch.cat((*pools, pool))
    extra = torch.tensor(ranked[len(used) :])
    require(len(extra.unique()) == 4 and not torch.isin(extra, used).any(), "Need new words")
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    _, x = rearrange(inputs["familiar"].cpu(), cues(tok)[:4], pool, seed=ASSIGNMENT)
    require(torch.equal(directions(x, symbols(tok)[0]), direction.cpu()), "Wrong direction")
    require(not (x == y.cpu()[:, None]).any() and len(torch.unique(x, dim=0)) == len(y), "Invalid questions")
    z = x[:96].clone()
    for old, new in zip(x[:96, -2:].unique(), extra, strict=True):
        z[z == old] = new
    require(torch.equal(directions(z, symbols(tok)[0]), direction[:96].cpu()), "Extra direction drift")
    require(not (z == y[:96].cpu()[:, None]).any(), "Answer in extra prompt")
    return x, y, pool, z


def run(a):
    require(not a.report.exists(), "Existing report")
    x, y, pool, z = panel(a)
    records = {}
    sources = {r["seed"]: r for r in controls(a.rescue)}
    for reader, seed in PLAN:
        small = restore(a.root, a.rescue, sources[seed])
        models = [checkpoint(small, a.replay / str(seed), s).cuda() for s in (START, END)]
        row = evaluate(models, x.cuda(), y, [EARLY, "0010", "1101", LATE])
        row["extra"] = evaluate(models, z.cuda(), y[:96], [EARLY, "0010", "1101", LATE])
        records[seed] = row
        print(seed, {k: v["D"] for k, v in row["cells"].items()}, flush=True)
    save(
        a.report,
        dict(
            records=records,
            prompts=digest(x),
            labels=digest(y.cpu()),
            pool=digest(pool),
            extra=digest(z),
            seed=ASSIGNMENT,
        ),
    )


if __name__ == "__main__":
    run(arguments(__doc__))
