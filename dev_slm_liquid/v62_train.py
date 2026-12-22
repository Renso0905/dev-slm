"""Paired v6.2 continuations. Only depth and delta use nonconstant training schedules."""

from functools import partial
from random import Random

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .supplied import load
from .v5_report import read
from .v6_balanced_train import REFERENCE, continue_fit, initialize
from .v6_train import UPDATES, args, stories, streams
from .v62 import ARMS, BASE, Context6
from .wheels import LOOPS

TRANSITION = 384


def depths(seed, mode):
    if mode != "depth":
        return [LOOPS] * UPDATES
    schedule = [2, 4, 6] * (UPDATES // 3)
    Random(seed + 6200).shuffle(schedule)
    require(len(schedule) == UPDATES and sum(schedule) == UPDATES * LOOPS, "Depth budget drift")
    return schedule


def prepare(a, seed, variant, rows):
    expand = partial(Context6.expand, variant=variant)
    system, provenance = initialize(a, seed, "mixed", rows, expand=expand)
    mode = system.neural.core.mode
    provenance["depth_digest"] = digest(torch.tensor(depths(seed, mode)))
    provenance["transition"] = TRANSITION if mode == "delta" else 0
    return f"{seed}.v62.{variant}", system, provenance


def train(a, tok, seed, variant, rows):
    name, system, provenance = prepare(a, seed, variant, rows)
    core = system.neural.core
    schedule = depths(seed, core.mode)

    def step_depth(step):
        if core.mode == "delta":
            core.mix = min(1.0, step / (TRANSITION - 1))
        return schedule[step]

    continue_fit(a, tok, seed, rows, name, system, provenance, step_depth=step_depth)


if __name__ == "__main__":
    a = args(arms=ARMS, default_arms=BASE)
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    require(digest(text) == read(REFERENCE)["story_pool"], "Wrong story pool")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in a.seeds:
        rows = streams(tok, seed, text)["mixed"]
        for arm in a.arms:
            train(a, tok, seed, arm, rows)
