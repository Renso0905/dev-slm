"""Train the eight mixed v6.1 arms on identical v6 windows and protected sessions."""

from functools import partial

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v5_report import read
from .v6_balanced import Balanced6
from .v6_balanced_train import REFERENCE, continue_fit, initialize
from .v6_train import args, stories, streams
from .v61 import ARMS, Gated6


def prepare(a, seed, variant, rows):
    expand = Balanced6.expand if variant == "balanced" else partial(Gated6.expand, variant=variant)
    system, provenance = initialize(a, seed, "mixed", rows, expand=expand)
    suffix = "6M.mixed" if variant == "balanced" else f"v61.{variant}"
    return f"{seed}.{suffix}", system, provenance


if __name__ == "__main__":
    a = args(arms=ARMS)
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    require(digest(text) == read(REFERENCE)["story_pool"], "Wrong story pool")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in a.seeds:
        rows = streams(tok, seed, text)["mixed"]
        for variant in a.arms:
            continue_fit(a, tok, seed, rows, *prepare(a, seed, variant, rows))
