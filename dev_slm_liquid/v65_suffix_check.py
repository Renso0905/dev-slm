"""Frozen follow-up on disjoint cue names and the contribution of two-token suffixes."""

from pathlib import Path

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v64_curriculum import pools, ranked_words
from .v64_eval import prompts
from .v64_train import PIN_64
from .v65_align import CROSS, FOLLOWUP, parser, source
from .v65_align_eval import natural, restore
from .v65_cross import cells, tag


def reserve(tok, text):
    train, held = pools(tok, text)
    plan = read(PIN_64)
    require(digest(train) == plan["train_pool"] and digest(held) == plan["held_pool"], "Original pools changed")
    start = len(train) + len(held)
    new = torch.tensor(ranked_words(tok, text)[start : start + 100])
    require(len(new.unique()) == 100 and not torch.isin(new, torch.cat((train, held))).any(), "Need 100 disjoint cues")
    return train, held, new


@torch.no_grad()
def omit_pair(model):
    # Skip both learned effects of matching a two-token sequence. Leave all other lengths unchanged.
    model.core.adapter.mix[1].zero_()


def run(a):
    require(not a.report.exists(), "Existing scorecard")
    tok = load(a.tokenizer)
    train, held, new = reserve(tok, stories(tok, a.cache, confirmation=True)[0])
    batches, labels = prompts(tok, train, held)
    extra, other = prompts(tok, train, new)
    old = read(CROSS)
    require(
        torch.equal(labels, other)
        and digest(labels) == old["labels"]
        and digest(batches["held"]) == old["prompts"]["archive"][1],
        "Probe drift",
    )
    ids = {"held": batches["held"].cuda(), "new": extra["held"].cuda()}
    labels = labels.cuda()
    records = {}
    for init, stream in cells():
        key = tag(init, stream)
        base, fp = source(a, init, stream)
        records[key] = {}
        for arm in ("base", FOLLOWUP, "without_pair"):
            model, _ = restore(base, fp, a.dest, key, "base" if arm == "base" else FOLLOWUP)
            if arm == "without_pair":
                omit_pair(model)
            model.cuda()
            records[key][arm] = {k: natural(model, x, labels) for k, x in ids.items()}
            print(key, arm, [v["groups"] for v in records[key][arm].values()], flush=True)
    save(a.report, dict(pool=digest(new), prompts=digest(extra["held"]), records=records))


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    run(p.parse_args())
