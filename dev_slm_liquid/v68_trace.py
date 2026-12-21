"""Trace the recurrent exchange against fixed evidence. Only 6302 has fine samples."""

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import PLAN, controls, restore
from .v63_gain import path
from .v65_cross import HISTORY
from .v65_evidence import development_panels, restored
from .v65_seed import ARCHIVE, FOCUS
from .v68_receiver import END, LATE, PRIOR, START, arguments, check, checkpoint, evaluate


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(PRIOR)
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    sources = {r["seed"]: r for r in controls(a.rescue)}
    archive = read(HISTORY)["records"]["rehearsal"]
    records = {}
    for reader, seed in sorted(PLAN, key=lambda pair: pair[1] != FOCUS):
        small = restore(a.root, a.rescue, sources[seed])
        folder = a.replay / str(seed)
        base = checkpoint(small, folder, START).cuda()
        data = {}
        for fine in [True, False] if seed == FOCUS else [False]:
            root = folder / "fine" if fine else folder
            fp = archive[str(seed)]["fingerprint"]
            for step, system in restored(small.memory, root, seed, reader, fp, fine=fine):
                current = path(system, 5).eval().cuda()
                row = evaluate([base, current], inputs["held"], y, ["0010", LATE])
                prior = ref["fine"] if fine else ref["records"][str(seed)]["early"]
                cells = row["cells"]
                check(cells["1.1111"], prior[step])
                if step in data:
                    require(row == data[step], "Fine and common replay differ")
                if int(step) == START:
                    require(all(c == cells["1.1111"] for c in cells.values()), "Identity swap drift")
                if int(step) == END:
                    print(seed, "boundary", cells["0.0010"]["D"], flush=True)
                data[step] = row
                if fine or int(step) % 384 == 0:
                    print(seed, step, cells["0.0010"]["D"], cells["0.1111"]["D"], cells["1.1111"]["D"], flush=True)
        records[seed] = dict(sorted(data.items(), key=lambda item: int(item[0])))
    save(a.report, dict(records=records, prompts=ref["prompts"]["held"], labels=ref["labels"]))


if __name__ == "__main__":
    run(arguments(__doc__))
