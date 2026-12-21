"""Resolve 6302's rehearsal transition and its later remapping trajectory."""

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
from .v6_train import stories, streams
from .v63_expand import PLAN, controls, expand, restore
from .v63_gain import path
from .v63_rescue import EVERY
from .v64_curriculum import curriculum, pools
from .v64_train import PIN_64, label
from .v65_cross import HISTORY
from .v65_evidence import arguments, measure, restored
from .v65_seed import ARCHIVE, FOCUS, prepare


def remap(a, small, reader, folder):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache)
    rows = streams(tok, FOCUS, text)["mixed"]
    system, schedule, info = expand(small, FOCUS, rows)
    variants, stats = curriculum(tok, rows, FOCUS, *pools(tok, text))
    batch = variants["remap"]
    pin = next(x for x in read(PIN_64)["seeds"] if x["seed"] == FOCUS)
    archived = read(a.trials / f"{label(FOCUS, 'remap')}.json")
    info.update(stream=digest(batch), curriculum="remap")
    require(
        stats == pin["stats"] and all(pin["arms"]["remap"][k] == v == archived[k] for k, v in info.items()),
        "Remap drift",
    )
    live = Sessions(system.memory, tok)
    require(live.measure() == LIVE, "Reader drift")
    folder.mkdir()
    torch.manual_seed(reader + 6001)
    model = system.neural.cuda()
    hashes = {}

    def capture(step):
        if step % EVERY == 0:
            with (folder / f"{step}.pt").open("xb") as out:
                torch.save(model.adapted().state_dict(), out)
            hashes[step] = _fingerprint(model)
        return schedule[step]

    summary = fit(
        model,
        batch.cuda(),
        steps=len(batch),
        midpoint=live.revise,
        trainable=model.adapted().parameters(),
        step_depth=capture,
    )
    model.cpu()
    final = read(HISTORY)["records"]["remap"][str(FOCUS)]["fingerprint"]
    require(
        live.revised and live.measure() == LIVE and summary["loss_by_64"] == archived["loss_by_64"],
        "Remap loss or memory drift",
    )
    require(system.metadata()["fingerprint"] == final == archived["fingerprint"], "Remap endpoint drift")
    hashes[len(batch)] = final
    save(folder / "verified.json", dict(hashes=hashes, stream=info["stream"]))
    return system, hashes


def run(a):
    panels, labels, sign = prepare(a, read(ARCHIVE))
    ids = panels["archive"][1].cuda()
    index = next(i for i, (_, s) in enumerate(PLAN) if s == FOCUS)
    reader = PLAN[index][0]
    small = restore(a.root, a.rescue, controls(a.rescue)[index])
    root = a.replay / str(FOCUS)
    main = read(root / "evidence.json")
    if a.fine:
        final = read(HISTORY)["records"]["rehearsal"][str(FOCUS)]["fingerprint"]
        series = {}
        for step, system in restored(small.memory, root / "fine", FOCUS, reader, final, fine=True):
            row = measure(path(system, 5).eval().cuda(), ids, labels, sign)
            if step in main["early"]:
                require(row == main["early"][step], "Rehearsal boundary drift")
            series[step] = row
            print(step, row["negative"], row["aligned"], row["corrected"]["groups"], flush=True)
        save(root / "fine.json", series)
        return
    folder = root / "remap"
    system, hashes = remap(a, small, reader, folder)
    series = {}
    for step, fp in reversed(hashes.items()):
        if step != max(hashes):
            state = torch.load(folder / f"{step}.pt", map_location="cpu", weights_only=True)
            system.neural.adapted().load_state_dict(state, strict=True)
        require(system.metadata()["fingerprint"] == fp, "Remap snapshot drift")
        model = path(system, 5).eval().cuda()
        row = measure(model, ids, labels, sign)
        model.cpu()
        series[step] = row
        if step in (0, max(hashes)):
            ref = main["stages"]["balanced" if step == 0 else "remap"]
            require(all(ref[k] == v for k, v in row.items()), "Continuation boundary drift")
        print(step, row["negative"], row["aligned"], row["corrected"]["groups"], flush=True)
    save(root / "remap.json", dict(sorted(series.items())))


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--fine", action="store_true")
    run(p.parse_args())
