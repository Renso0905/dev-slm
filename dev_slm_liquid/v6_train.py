"""Train paired continuations, holding the stream and all non-Core weights fixed."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_memory import Sessions
from .bundle_v49 import SEEDS
from .context_fit import fit
from .context_play import BATCH, STEPS, WIDTH
from .format_audit import verify
from .format_train import practice
from .nextlat_v49 import HOLDOUT, digest, windows
from .nextlat_v49 import WIDTH as STORY_WIDTH
from .pass_report import require
from .pass_train import save
from .study_efficiency import ROWS, parent
from .study_v4111 import filtered
from .supplied import load
from .v5_report import read
from .v6 import BACA6, WIDTHS, widen
from .wheel_eval import predict
from .wheels import LOOPS

ARMS = ("mixed", "shuffled")
UPDATES = 2 * STEPS
POSITIONS = UPDATES * BATCH * (WIDTH - 1)
PRIOR = Path("reports/bi_liquid_balance.json")


def stories(tok, cache, *, reserve=False, confirmation=False):
    require(cache.is_file(), "Expected verified filtered cache")
    start = 2 * ROWS + STEPS * BATCH
    size = (6 if confirmation else 5 if reserve else 4) * HOLDOUT
    rows, tests = windows(*filtered(None, cache), tok, start + STEPS * BATCH, size, STORY_WIDTH)
    _, confirm, audit, fresh, *extra = tests.split(HOLDOUT)
    old = read(PRIOR)
    require(digest(rows[2 * ROWS : start, :WIDTH].contiguous()) == old["story_pool"], "Previous training slice changed")
    held = dict(confirm=confirm, audit=audit)
    require({k: digest(x) for k, x in held.items()} == old["held"], "Story evaluation changed")
    prefixes = torch.cat((rows[:, :WIDTH], tests[:, :WIDTH]))
    require(len(set(map(tuple, prefixes.tolist()))) == len(prefixes), "Duplicate story prefix")
    held["fresh"] = fresh
    if reserve:
        held["reserve"] = extra[0]
    if confirmation:
        held["confirmation"] = extra[1]
    return rows[start:, :WIDTH].contiguous().view(STEPS, BATCH, WIDTH), held


def mix(game, text):
    require(game.shape == text.shape == (STEPS, BATCH, WIDTH), "Unmatched streams")
    return torch.cat([x.view(UPDATES, BATCH // 2, WIDTH) for x in (game, text)], dim=1)


def streams(tok, seed, text):
    games = practice(tok, seed + 900000)
    verify(tok, games)
    return {k: mix(games[k], text) for k in ARMS}


def start(a, seed, tier, sample):
    bank, fp = parent(a.root, seed)
    pin = read(PRIOR)["seeds"][str(seed)]
    system = BACA6.build(bank, "3M")
    model = system.neural
    model.core.load_state_dict(torch.load(a.balanced / f"{seed}.balanced.pt", map_location="cpu", weights_only=True))
    require(
        pin["parent"] == fp and _fingerprint(model) == pin["arms"]["balanced"]["fingerprint"], "Wrong balanced endpoint"
    )
    if tier == "5M":
        before = predict(model, sample, LOOPS)
        widen(model.core, seed)
        system.tier = tier
        after = predict(model, sample, LOOPS)
        for x, y in zip(before, after, strict=True):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-5)
    require(system.tier == tier, "Unknown tier")
    system.budget()
    return system


def run(a, tok, seed, tier, arm, rows):
    name = f"{seed}.{tier}.{arm}"
    system = start(a, seed, tier, rows[0, :, :-1])
    initial = system.metadata()
    live = Sessions(system.memory, tok)
    before = live.measure()
    print(name, system.budget(), before, flush=True)
    torch.manual_seed(seed + 6001)
    model = system.neural
    stats = fit(model.cuda(), rows.cuda(), steps=UPDATES, midpoint=live.revise)
    model.cpu()
    after = live.measure()
    meta = system.metadata()
    require(
        live.revised and meta["parent"] == initial["parent"] and meta["fingerprint"] != initial["fingerprint"],
        "Update drift",
    )
    if tier == "5M":
        added = model.core.base.step[2].weight[:, WIDTHS["3M"] :]
        require(bool(added.detach().abs().sum(0).gt(0).all()), "Inactive expansion")
    path = a.out / f"{name}.pt"
    system.export(path, a.root / str(seed) / "v49.pt")
    require(BACA6.load(path).metadata() == meta, "Reload drift")
    save(
        a.out / f"{name}.json",
        dict(
            **meta,
            arm=arm,
            start=initial["fingerprint"],
            stream=digest(rows),
            positions=POSITIONS,
            before=before,
            after=after,
            **stats,
        ),
    )
    print(name, after, stats["seconds"], flush=True)


def parser(*, evaluation=False, report=False, arms=ARMS, default_arms=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "root", "balanced", "cache", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=arms, default=default_arms or arms)
    if report:
        p.add_argument("--dest", required=True, type=Path)
    if evaluation:
        p.add_argument("--prior", action="store_true", help="Replay only the common starting points")
    return p


def args(**options):
    a = parser(**options).parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


if __name__ == "__main__":
    a = args()
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    print(torch.__version__, torch.cuda.get_device_name(), digest(text), flush=True)
    for seed in a.seeds:
        raw = streams(tok, seed, text)
        for j, arm in enumerate(a.arms):
            for tier in WIDTHS if (seed + j) % 2 else reversed(WIDTHS):
                run(a, tok, seed, tier, arm, raw[arm])
