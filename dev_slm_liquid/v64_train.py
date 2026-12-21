"""Bi-Liquid BACA v6.4 — paired curriculum interventions during the 3M to 6M continuation."""

from copy import deepcopy
from pathlib import Path

import torch

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced_train import REFERENCE, continue_fit
from .v6_train import stories, streams
from .v62 import Context6
from .v63_expand import PLAN, controls, expand, name, parser, restore
from .v63_expand_eval import verify
from .v64_curriculum import ARMS, curriculum, pools

REFERENCE_63 = Path("reports/bi_liquid_v63_expansion.json")
PIN_64 = Path("reports/bi_liquid_v64_plan.json")


def label(seed, arm):
    return f"{seed}.v64.{arm}"


def order(i):
    j = i % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def verify_control(folder, source, record):
    seed = source["seed"]
    model = Context6.load(folder / f"{name(seed)}.pt")
    fit = read(folder / f"{name(seed)}.json")
    verify(model.metadata(), fit, record["plan"], source)
    require(record["seed"] == seed and record["fingerprint"] == fit["fingerprint"], "Control mismatch")
    return model


def prepare(a, tok):
    text, _ = stories(tok, a.cache)
    require(digest(text) == read(REFERENCE)["story_pool"], "Story stream changed")
    train, held = pools(tok, text)
    src = controls(a.rescue)
    archive = read(REFERENCE_63)["records"]
    manifest = dict(train_pool=digest(train), held_pool=digest(held), seeds=[])
    ready = []
    for source, ref in zip(src, archive, strict=True):
        seed = source["seed"]
        verify_control(a.control, source, ref)
        small = restore(a.root, a.rescue, source)
        rows = streams(tok, seed, text)["mixed"]
        system, schedule, info = expand(small, seed, rows)
        require(info == ref["plan"], "Unmatched control initialization or training stream")
        variants, stats = curriculum(tok, rows, seed, train, held)
        require(stats["alphabets"] == 4096 and stats["cue_count"] == 1000, "Incomplete remapping")
        info_by_arm = {}
        for arm, batch in variants.items():
            info_by_arm[arm] = dict(info, stream=digest(batch), curriculum=arm, baseline=ref["fingerprint"])
        require(len({info["stream"], *(x["stream"] for x in info_by_arm.values())}) == 4, "Duplicate arm")
        manifest["seeds"].append(dict(seed=seed, stats=stats, arms=info_by_arm))
        ready.append((system, schedule, variants))
        print("VERIFIED", seed, stats, flush=True)
    return manifest, ready


def run(a):
    tok = load(a.tokenizer)
    plan, ready = prepare(a, tok)
    require(plan == read(PIN_64), "Different curriculum from the archived preflight")
    if a.preflight:
        a.out.mkdir(parents=True, exist_ok=False)
        save(a.out / "plan.json", plan)
        return
    require(read(a.out / "plan.json") == plan, "Preflight drift")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for i, ((lineage, seed), (system, schedule, variants)) in enumerate(zip(PLAN, ready, strict=True)):
        for arm in order(i):
            tag = label(seed, arm)
            info = plan["seeds"][i]["arms"][arm]
            if a.resume and (a.out / f"{tag}.json").is_file():
                meta = Context6.load(a.out / f"{tag}.pt").metadata()
                fit = read(a.out / f"{tag}.json")
                verify(meta, fit, info, controls(a.rescue)[i])
                continue
            copy = deepcopy(system)
            require(copy.metadata()["fingerprint"] == info["start"], "Starting weights changed")
            continue_fit(a, tok, lineage, variants[arm], tag, copy, info, step_depth=schedule.__getitem__)
            print("COMPLETE", seed, arm, flush=True)
    print("ALL 18 CURRICULUM FITS COMPLETE", flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("control", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--resume", action="store_true")
    run(p.parse_args())
