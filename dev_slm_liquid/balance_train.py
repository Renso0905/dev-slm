"""Matched game/story continuations with an independent protected memory session."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_memory import Sessions
from .bundle_v49 import SEEDS
from .context_fit import fit
from .context_play import BATCH, STEPS, WIDTH
from .format_audit import verify
from .format_train import practice, restore
from .nextlat_v49 import HOLDOUT, digest, windows
from .nextlat_v49 import WIDTH as STORY_WIDTH
from .pass_report import require
from .pass_train import save
from .study_efficiency import ROWS
from .study_v4111 import filtered
from .supplied import load
from .v5_report import read
from .v5_train import LIMIT

MIXES = ("balanced", "stories_last", "games_last")
ARMS = (*MIXES, "games", "stories", "shuffled")
OFFSET = 431000


def stories(tok, cache):
    require(cache.is_file(), "Expected verified filtered document cache")
    rows, tests = windows(*filtered(None, cache), tok, 2 * ROWS + STEPS * BATCH, 3 * HOLDOUT, STORY_WIDTH)
    previous, confirm, audit = tests.split(HOLDOUT)
    ref = read(Path("reports/bi_liquid_efficiency.json"))
    require(digest(rows[:ROWS]) == ref["stream"] and digest(previous) == ref["holdout"], "Original story data changed")
    require(digest(confirm) == read(Path("reports/bi_liquid_formats.json"))["held"], "Confirmation panel changed")
    prefixes = torch.cat((rows[:, :WIDTH], tests[:, :WIDTH]))
    require(len(set(map(tuple, prefixes.tolist()))) == len(prefixes), "Duplicate story prefix")
    text = rows[2 * ROWS :, :WIDTH].contiguous().view(STEPS, BATCH, WIDTH)
    return text, dict(confirm=confirm, audit=audit)


def schedules(games, shuffled, text):
    if games.shape != shuffled.shape or games.shape != text.shape or len(games) % 6 or games.size(1) % 2:
        raise ValueError("Expected matched whole games, twins and stories")
    half = len(games) // 2

    def mix(x):
        return torch.cat([s[:half].reshape(len(x), x.size(1) // 2, -1) for s in (x, text)], 1)

    return dict(
        balanced=mix(games),
        stories_last=torch.cat((games[:half], text[:half])),
        games_last=torch.cat((text[:half], games[:half])),
        games=games,
        stories=text,
        shuffled=mix(shuffled),
    )


def streams(tok, seed, text):
    game = practice(tok, seed + OFFSET)
    verify(tok, game)
    return schedules(game["mixed"], game["shuffled"], text)


def start(a, seed):
    model, entries, parent = restore(a, seed)
    pin = read(Path("reports/bi_liquid_formats.json"))["seeds"][str(seed)]["arms"]["mixed"]
    model.core.load_state_dict(torch.load(a.formats / f"{seed}.mixed.pt", map_location="cpu", weights_only=True))
    require(_fingerprint(model) == pin["fingerprint"] and entries == pin["entries"] <= LIMIT, "Wrong mixed checkpoint")
    return model, entries, parent


def train(a):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    print(torch.__version__, torch.cuda.get_device_name(), digest(text), flush=True)
    for j, seed in enumerate(a.seeds):
        rows = streams(tok, seed, text)
        for name in a.arms[j:] + a.arms[:j]:
            model, entries, parent = start(a, seed)
            fp, initial = _fingerprint(model), _fingerprint(parent)
            live = Sessions(parent, tok)
            before = live.measure()
            print(seed, name, "before", before, flush=True)
            stats = fit(model.cuda(), rows[name].cuda(), midpoint=live.revise)
            model.cpu()
            after = live.measure()
            final = _fingerprint(model)
            require(live.revised and final != fp and _fingerprint(parent) == initial, "Unexpected training scope")
            with (a.out / f"{seed}.{name}.pt").open("xb") as f:
                torch.save(model.core.state_dict(), f)
            save(
                a.out / f"{seed}.{name}.json",
                dict(
                    seed=seed,
                    arm=name,
                    start=fp,
                    parent=initial,
                    fingerprint=final,
                    stream=digest(rows[name]),
                    entries=entries,
                    before=before,
                    after=after,
                    **stats,
                ),
            )
            print(seed, name, "after", after, stats["seconds"], flush=True)


def args(evaluation=False):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "wheels", "previous", "interactions", "formats", "cache", "out"):
        p.add_argument(name, type=Path)
    if evaluation:
        p.add_argument("--dest", required=True, type=Path)
    else:
        p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
        p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


if __name__ == "__main__":
    train(args())
