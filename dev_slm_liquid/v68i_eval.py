"""Score paired trajectories first, then apply the locked v6.8I interventions."""

import argparse
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v63_rescue import EVERY
from .v65_evidence import development_panels
from .v65_seed import ARCHIVE
from .v68_panel import panel
from .v68_receiver import checkpoint, evaluate
from .v68b_eval import assess, cache
from .v68e_eval import BASE
from .v68e_eval import evaluate as behavior
from .v68e_train import SEED
from .v68f_train import JOIN
from .v68g_eval import outcome
from .v68g_train import validate
from .v68h import KEYS, PARTS, decompose, identity, native
from .v68i_rules import LATE, contrast, decision, onset, signature
from .v68i_train import LOCK, ROWS, STREAMS, design


def cross(models, refs, x, y):
    a, b = models
    state = a.state_dict()
    shared = b.state_dict()
    require(
        state.keys() == shared.keys()
        and all(torch.equal(v, shared[k]) for k, v in state.items() if not k.startswith("core.")),
        "Reader drift",
    )
    before = [_fingerprint(m) for m in models]
    require(native(a, x, y) == refs[0]["native"], "First native mismatch")
    result = evaluate(models, x, y, KEYS)
    require(result["native"] == refs[1]["native"], "Second native mismatch")
    require(before == [_fingerprint(m) for m in models], "Frozen weights changed")
    for bit, ref in zip("01", refs, strict=True):
        own = result["cells"][bit + "." + bit * 4]
        require(all(own[k] == v for k, v in ref["corrected"].items()), "Corrected counts drift")
    cells = {k.replace(".", ""): {m: v[m] for m in ("D", "aligned", "groups")} for k, v in result["cells"].items()}
    identity(cells, refs)
    return dict(cells=cells, **decompose(cells))


def interventions(small, root, s, records, forks, x, y):
    summaries = {h: outcome(records[h]["trace"]) for h in ROWS}

    def pair(left, right):
        models = []
        refs = []
        for h, t in (left, right):
            folder = root / h / s
            require(read(folder / "verified.json")["hashes"] == records[h]["hashes"], "Snapshot drift")
            models.append(checkpoint(small, folder, int(t)).cuda())
            refs.append(forks[h] if int(t) == JOIN else records[h]["trace"][str(t)])
        return cross(models, refs, x, y)

    primary = {t: pair(("960", t), ("672", t)) for t in LATE}
    status = contrast(summaries, primary)
    print("Primary", s, status["status"], status.get("donor"), status.get("strict"), flush=True)
    fork_swaps, windows = {}, {}
    for h, r in summaries.items():
        if r["presence"]:
            row = pair((h, JOIN), (h, 2304))
            if forks[h]["corrected"]["groups"] < 35:
                row["signature"] = signature(row["cells"], "1")
            fork_swaps[h] = row
        first = r["first_ge35"]
        if first is not None and first > BASE:
            row = pair((h, first - EVERY), (h, first))
            windows[h] = dict(end=first, ratios=onset(row["cells"]), **row)
    return dict(primary=primary, status=status, fork_swaps=fork_swaps, windows=windows)


def run(a):
    plan = design()
    require(not a.report.exists() and read(a.out / "plan.json") == plan, "Existing report or wrong plan")
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    other, labels, _, _ = panel(a)
    hashes = dict(prompts=digest(x.cpu()), labels=digest(y.cpu()), reassigned=digest(other))
    require(
        len(y) == 2400 and hashes == plan["frozen_panel_reference"] and digest(labels.cpu()) == hashes["labels"],
        "Panel drift",
    )
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    records = {str(s): {} for s in STREAMS}
    work = a.out / "frozen"
    work.mkdir()
    forks = {}
    for h in ROWS:
        root = a.out / h
        fork = read(root / "fork.json")
        require(fork == plan["histories"][h]["fork"], "Fork drift")
        for s in records:
            folder = root / s
            info = read(folder / "verified.json")
            validate(info, plan, h, int(s), fork["moments"])
            if h not in forks:
                m = checkpoint(small, folder, JOIN).cuda()
                forks[h] = assess(m, m, cache(m, x), y, direction)
            trace = behavior(small, folder, x, y, direction, other.cuda(), h, None)
            records[s][h] = dict(**info, trace=trace)
            save(work / f"{s}.{h}.json", records[s][h])
            result = outcome(trace)
            print("Behavior", h, s, result["late"], result["presence"], flush=True)
    pairs = {}
    for s, row in records.items():
        pairs[s] = interventions(small, a.out, s, row, forks, x, y)
        save(work / f"{s}.json", pairs[s])
        print("Verified", s, "interventions", flush=True)
    stats = decision({s: p["status"] for s, p in pairs.items()})
    save(
        a.report, dict(plan_sha256=LOCK, parts=PARTS, **hashes, forks=forks, records=records, pairs=pairs, stats=stats)
    )
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "rescue", "cache", "out", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
