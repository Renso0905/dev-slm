"""Bi-Liquid BACA v6.7. Change the remapping curriculum after a verified 192-update start."""

from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_memory import Sessions
from .balance_report import LIVE
from .context_fit import fit
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced_train import check_active
from .v6_train import POSITIONS, UPDATES, stories, streams
from .v62 import Context6
from .v63_expand import PLAN, controls, expand, restore
from .v64_curriculum import curriculum, games, pools
from .v64_train import PIN_64, label
from .v66_train import GAIN, PRIMARY, parser

ORIGINAL = Path("reports/bi_liquid_v66.json")
SWITCH = PRIMARY
ARMS = ("early", "reduced", "protected")
CONTROL = "continuous"


def phase_streams(original, mapped, seed, switch=SWITCH):
    """Keep the exact original 50% stream, then use zero or two of its four mapped pairs per batch."""
    require(
        original.shape == mapped.shape and 0 < switch < len(original) and switch % 6 == len(original) % 6 == 0,
        "Incomplete phase",
    )
    require(torch.equal(original[:, 16:], mapped[:, 16:]), "Story drift")
    game_changes = (games(original) != games(mapped)).any(dim=(-1, -2))
    require(torch.equal(game_changes[:, :, 0], game_changes[:, :, 1]), "Split opposite pair")
    changed = game_changes[:, :, 0]
    active = torch.arange(len(original)) % 6 < 4
    require(torch.equal(changed.sum(1), active.long() * 4), "Unexpected remapping rate")
    early = original.clone()
    early[:switch] = mapped[:switch]
    reduced = early.clone()
    # Choose a subset of the four already-remapped pairs, with a dedicated generator.
    available = changed[switch:]
    rng = torch.Generator().manual_seed(seed + 67000)
    rank = torch.rand(available.shape, generator=rng).masked_fill(~available, 2.0)
    keep = (rank.argsort(1).argsort(1) < 2) & available
    require(torch.equal(keep.sum(1), active[switch:].long() * 2), "Reduced rate drift")
    games(reduced)[switch:][keep] = games(mapped)[switch:][keep]
    require(
        torch.equal((games(reduced)[switch:] != games(original)[switch:]).any(dim=(-1, -2, -3)), keep), "Pair drift"
    )
    return {CONTROL: mapped, "early": early, "reduced": reduced, "protected": early}


def prepare(a, tok, text, source, pin):
    seed = source["seed"]
    small = restore(a.root, a.rescue, source)
    original = streams(tok, seed, text)["mixed"]
    system, depths, info = expand(small, seed, original)
    variants, stats = curriculum(tok, original, seed, *pools(tok, text))
    batches = phase_streams(original, variants["remap"], seed)
    archived = read(a.trials / f"{label(seed, 'remap')}.json")
    ref = read(ORIGINAL)["records"][str(seed)]
    info.update(stream=digest(batches[CONTROL]), curriculum="remap")
    require(
        pin["seed"] == seed
        and pin["stats"] == stats
        and len(depths) == len(original) == UPDATES
        and all(pin["arms"]["remap"][k] == v == archived[k] for k, v in info.items()),
        "Wrong source, depth or remapping",
    )
    control = Context6.load(a.trials / f"{label(seed, 'remap')}.pt")
    require(
        control.metadata()["fingerprint"] == archived["fingerprint"] == ref["steps"][str(UPDATES)]["fingerprint"]
        and ref["reader"] == source["parent"] == system.memory.seed,
        "Wrong control",
    )
    hashes = {arm: digest(x) for arm, x in batches.items()}
    require(
        len(set(hashes.values())) == 3 and hashes["early"] == hashes["protected"], "Expected three training streams"
    )
    plan = dict(
        seed=seed,
        reader=source["parent"],
        source=info["source"],
        start=info["start"],
        depth=info["depth_digest"],
        streams=hashes,
        prefix=ref["steps"][str(SWITCH)]["fingerprint"],
        control=archived["fingerprint"],
        stories=digest(original[:, 16:].contiguous()),
        prefix_loss=archived["loss_by_64"][: SWITCH // 64],
    )
    return system, depths, batches, plan


def transition(model, arm, expected):
    require(arm in ARMS and _fingerprint(model) == expected, "Shared starting trajectory changed")
    before = _fingerprint(model.core)
    if arm == "protected":
        model.core.requires_grad_(False)
    return before


def name(seed, arm):
    return f"{seed}.v67.{arm}"


def train(a, tok, system, depths, batch, plan, arm):
    seed, reader = plan["seed"], plan["reader"]
    key = name(seed, arm)
    require(system.metadata()["fingerprint"] == plan["start"] and digest(batch) == plan["streams"][arm], "Fit drift")
    live = Sessions(system.memory, tok)
    require(live.measure() == LIVE, "Reader drift")
    torch.manual_seed(reader + 6001)
    model = system.neural.cuda()
    core_before = None

    def depth(step):
        nonlocal core_before
        # fit calls this after zero_grad and before the next forward. AdamW skips parameters without gradients.
        if step == SWITCH:
            core_before = transition(model, arm, plan["prefix"])
            print(key, "verified switch", step, flush=True)
        return depths[step]

    print("Fitting", key, flush=True)
    stats = fit(
        model,
        batch.cuda(),
        steps=UPDATES,
        midpoint=live.revise,
        trainable=model.adapted().parameters(),
        step_depth=depth,
    )
    model.cpu()
    core_after = _fingerprint(model.core)
    require(core_before is not None and (core_before == core_after) == (arm == "protected"), "Core update scope drift")
    # Restore the normal export schema after verifying the frozen Core.
    model.core.requires_grad_(True)
    check_active(model)
    require(
        live.revised and live.measure() == LIVE and stats["loss_by_64"][: SWITCH // 64] == plan["prefix_loss"],
        "Protected memory or early losses changed",
    )
    meta = system.metadata()
    require(meta["fingerprint"] not in (plan["prefix"], plan["control"]), "Expected new endpoint")
    output = a.out / f"{key}.pt"
    system.export(output, a.root / str(reader) / "v49.pt")
    require(Context6.load(output).metadata() == meta, "Reload drift")
    save(
        a.out / f"{key}.json",
        dict(
            seed=seed,
            reader=reader,
            arm=arm,
            stream=plan["streams"][arm],
            prefix=plan["prefix"],
            fingerprint=meta["fingerprint"],
            core_before=core_before,
            core_after=core_after,
            **stats,
        ),
    )
    print("Complete", key, stats["seconds"], flush=True)


def run(a):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    ready = []
    for (reader, seed), source, pin in zip(PLAN, controls(a.rescue), read(PIN_64)["seeds"], strict=True):
        require((source["parent"], source["seed"]) == (reader, seed), "Seed drift")
        ready.append(prepare(a, tok, text, source, pin))
        print("Verified", seed, flush=True)
    plans = [r[-1] for r in ready]
    require(len({p["stories"] for p in plans}) == 1, "Unpaired stories")
    manifest = dict(switch=SWITCH, updates=UPDATES, positions=POSITIONS, gain=GAIN, arms=[CONTROL, *ARMS], plans=plans)
    if a.resume:
        require(read(a.out / "plan.json") == manifest, "Plan changed")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out / "plan.json", manifest)
    for i, (system, depths, batches, plan) in enumerate(ready):
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            key = name(plan["seed"], arm)
            if a.resume and (a.out / f"{key}.json").exists():
                ref = read(a.out / f"{key}.json")
                require(
                    ref["fingerprint"] == Context6.load(a.out / f"{key}.pt").metadata()["fingerprint"]
                    and ref["stream"] == plan["streams"][arm]
                    and ref["prefix"] == plan["prefix"],
                    "Resume drift",
                )
                continue
            train(a, tok, deepcopy(system), depths, batches[arm], plan, arm)
    print("All 18 phased runs complete", flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
