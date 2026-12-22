"""Paired endpoint and step-192 retention checks for Bi-Liquid BACA v6.7."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v6_train import POSITIONS, UPDATES
from .v62 import Context6
from .v63_expand import PLAN
from .v63_gain import path
from .v64_eval import DEPTH
from .v64_train import label
from .v66_eval import FRESH_SEED, prepare, score_checkpoint
from .v67_train import ARMS, CONTROL, GAIN, ORIGINAL, SWITCH, name, parser


def endpoint(a, plan, arm):
    seed = plan["seed"]
    if arm == CONTROL:
        model = Context6.load(a.trials / f"{label(seed, 'remap')}.pt")
        expected = plan["control"]
    else:
        key = name(seed, arm)
        row = read(a.out / f"{key}.json")
        model = Context6.load(a.out / f"{key}.pt")
        require(
            row["arm"] == arm
            and row["reader"] == plan["reader"]
            and row["seed"] == seed
            and row["prefix"] == plan["prefix"]
            and row["stream"] == plan["streams"][arm]
            and row["loss_by_64"][: SWITCH // 64] == plan["prefix_loss"]
            and len(row["loss_by_64"]) == UPDATES // 64,
            "Wrong trial",
        )
        require(
            _fingerprint(model.neural.core) == row["core_after"]
            and (row["core_before"] == row["core_after"]) == (arm == "protected"),
            "Core scope drift",
        )
        expected = row["fingerprint"]
    require(model.memory.seed == plan["reader"] and model.metadata()["fingerprint"] == expected, "Endpoint drift")
    return model, expected


def verify_plan(manifest, old):
    require(
        manifest["arms"] == [CONTROL, *ARMS]
        and manifest["updates"] == UPDATES
        and manifest["positions"] == POSITIONS
        and manifest["switch"] == SWITCH
        and manifest["gain"] == GAIN,
        "Study settings changed",
    )
    plans = manifest["plans"]
    require(len({r["stories"] for r in plans}) == 1, "Different story streams")
    for (reader, seed), plan in zip(PLAN, plans, strict=True):
        ref = old["records"][str(seed)]
        h = plan["streams"]
        require(
            plan["reader"] == reader == ref["reader"]
            and plan["seed"] == seed
            and h["early"] == h["protected"]
            and len(set(h.values())) == 3
            and plan["prefix"] == ref["steps"][str(SWITCH)]["fingerprint"]
            and plan["control"] == ref["steps"][str(UPDATES)]["fingerprint"],
            "Plan drift",
        )


def score_seed(a, plan, ref, battery):
    seed = plan["seed"]
    full, fp = endpoint(a, plan, CONTROL)
    control, baseline = score_checkpoint(path(full, 5).eval(), fp, *battery)
    require(control == ref["steps"][str(UPDATES)], "Continuous control replay drift")
    state = torch.load(a.prefixes / str(seed) / f"{SWITCH}.pt", map_location="cpu", weights_only=True)
    full.neural.adapted().load_state_dict(state, strict=True)
    require(full.metadata()["fingerprint"] == plan["prefix"], "Step 192 drift")
    prefix, early = score_checkpoint(path(full, 5).eval(), plan["prefix"], *battery, baseline)
    require(prefix == ref["steps"][str(SWITCH)], "Short checkpoint replay drift")
    print("Replayed", seed, flush=True)
    results = {}
    for arm in (CONTROL, *ARMS):
        if arm == CONTROL:
            scores, solved = control, baseline
        else:
            model, fp = endpoint(a, plan, arm)
            meta = read(a.out / f"{name(seed, arm)}.json")
            require(meta["core_before"] == _fingerprint(full.neural.core), "Wrong starting Core")
            scores, solved = score_checkpoint(path(model, 5).eval(), fp, *battery, baseline)
        for (setting, panel), wins in solved.items():
            scores[setting][panel]["retained"] = int((early[setting, panel] & wins).sum())
        results[arm] = scores
        g = scores["gated"]
        print(
            seed,
            arm,
            *[g[k]["groups"] for k in ("held", "new", "fresh", "familiar")],
            "corrected",
            scores["corrected"]["held"]["groups"],
            g["standard"],
            flush=True,
        )
    return dict(reader=plan["reader"], seed=seed, arms=results)


def run(a):
    manifest = read(a.out / "plan.json")
    old = read(ORIGINAL)
    verify_plan(manifest, old)
    standard, inputs, labels, direction, pool = prepare(a)
    require(
        old["depth"] == DEPTH
        and old["input_gain"] == 0.625
        and old["fresh_seed"] == FRESH_SEED
        and old["fresh_pool"] == digest(pool)
        and old["labels"] == digest(labels.cpu())
        and old["prompts"] == {k: digest(x.cpu()) for k, x in inputs.items()},
        "Panel drift",
    )
    for plan in manifest["plans"]:
        seed = plan["seed"]
        if a.seeds and seed not in a.seeds:
            continue
        dest = a.out / f"{seed}.scores.json"
        require(not dest.exists(), "Existing scores")
        record = score_seed(a, plan, old["records"][str(seed)], (standard, inputs, labels, direction))
        save(dest, record)


def combine(a):
    old = read(ORIGINAL)
    manifest = read(a.out / "plan.json")
    verify_plan(manifest, old)
    records = {}
    for plan in manifest["plans"]:
        seed = plan["seed"]
        row = read(a.out / f"{seed}.scores.json")
        require(
            row["reader"] == plan["reader"] and row["seed"] == seed and list(row["arms"]) == manifest["arms"],
            "Unpaired scores",
        )
        for arm in manifest["arms"]:
            _, fp = endpoint(a, plan, arm)
            require(fp == row["arms"][arm]["fingerprint"], "Wrong scored endpoint")
        records[seed] = row
    header = {k: old[k] for k in ("depth", "input_gain", "fresh_seed", "fresh_pool", "prompts", "labels")}
    save(a.report, dict(**header, plan=manifest, records=records))


if __name__ == "__main__":
    p = parser()
    p.add_argument("prefixes", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--seeds", type=int, nargs="+", choices=[s for _, s in PLAN])
    mode.add_argument("--report", type=Path, help="Combine the six completed evaluations")
    args = p.parse_args()
    if args.report:
        combine(args)
    else:
        run(args)
