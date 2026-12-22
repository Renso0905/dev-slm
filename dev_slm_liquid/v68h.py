"""Frozen v6.8H factorial swaps across time, history and continuation."""

import argparse
from itertools import combinations, product
from math import comb, isclose
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v65 import decode, encode, score
from .v65_evidence import counts, development_panels
from .v65_seed import ARCHIVE
from .v68_receiver import checkpoint, evaluate
from .v68e_train import SEED
from .v68f_train import HISTORIES
from .v68g_train import LOCK, frozen, validate

REFERENCE = Path("reports/bi_liquid_v68g.json")
STREAMS = ("680702", "680704")
AGES = (1920, 2208, 2304)
WINDOWS = ((1824, 1920), (2112, 2208))
PARTS = ("read", "prefix", "question", "recurrence", "projection")
KEYS = tuple("".join(bits) for bits in product("01", repeat=4))
FOCAL = ("time.960.680702.1920", "time.672.680702.1920", "time.672.680704.2208")


def comparisons():
    for h, s, (a, b) in product(HISTORIES, STREAMS, WINDOWS):
        yield f"time.{h}.{s}.{b}", (h, s, a), (h, s, b)
    for (a, b), s, t in product(combinations(HISTORIES, 2), STREAMS, AGES):
        yield f"history.{a}-{b}.{s}.{t}", (a, s, t), (b, s, t)
    for h, t in product(HISTORIES, AGES):
        yield f"stream.{h}.{t}", (h, STREAMS[1], t), (h, STREAMS[0], t)


def decompose(cells):
    """Average each replacement's marginal D over all orders, grouped by predecessor set."""
    d = {k: v["D"] for k, v in cells.items()}
    require(set(d) == {r + k for r in "01" for k in KEYS}, "Incomplete factorial")
    terms = {}
    for i, part in enumerate(PARTS):
        terms[part] = sum(
            (d[k[:i] + "1" + k[i + 1 :]] - v) / (5 * comb(4, k.count("1"))) for k, v in d.items() if k[i] == "0"
        )
    gap = d["11111"] - d["00000"]
    require(isclose(sum(terms.values()), gap, abs_tol=1e-9), "Attribution mismatch")
    return dict(
        delta=round(gap, 7),
        interaction=round(d["11111"] - d["01111"] - d["10000"] + d["00000"], 7),
        contributions={p: round(v, 7) for p, v in terms.items()},
    )


def recurrence(cells):
    rows = []
    for bit in "01":
        a, swap, restore, b = (cells[bit + k]["D"] for k in ("0000", "0010", "1101", "1111"))
        gain = b - a
        rows.append(
            dict(
                gain=round(gain, 7),
                recovery=(swap - a) / gain if gain > 0 else None,
                removal=(b - restore) / gain if gain > 0 else None,
            )
        )
    passed = all(r["gain"] > 0 and r["recovery"] >= 0.70 and r["removal"] >= 0.70 for r in rows)
    return dict(reads=rows, passed=passed)


def identity(cells, refs):
    for bit, ref in zip("01", refs, strict=True):
        own = cells[bit * 5]
        require(
            own["groups"] == ref["corrected"]["groups"]
            and own["aligned"] == ref["aligned"]
            and abs(own["D"] - ref["D"]) < 1e-6,
            "Unmodified response drift",
        )


@torch.inference_mode()
def native(model, x, y):
    hits = []
    for i in range(0, len(y), 96):
        sl = slice(i, i + 96)
        out = encode(model, x[sl], False)[0]
        hits.append(score(decode(model, out), y[sl])[:, 0])
    return counts(torch.cat(hits).bool())


def load_models(a, ref, x, y):
    plan = frozen()
    require(read(a.replay / "plan.json") == plan and ref["plan_sha256"] == LOCK, "Wrong v6.8G plan")
    source = next(r for r in controls(a.rescue) if r["seed"] == SEED)
    small = restore(a.root, a.rescue, source)
    models = {}
    outside = None
    for h, s in product(HISTORIES, STREAMS):
        folder = a.replay / h / s
        manifest = read(folder / "verified.json")
        record = ref["records"][h][s]
        fork = read(folder.parent / "fork.json")
        validate(manifest, plan, h, int(s), fork["moments"])
        require(fork == ref["forks"][h] and dict(**manifest, trace=record["trace"]) == record, "Archive drift")
        for t in sorted(set(AGES).union(*WINDOWS)):
            model = checkpoint(small, folder, t)
            shared = {k: v for k, v in model.state_dict().items() if not k.startswith("core.")}
            if outside is None:
                outside = shared
            require(
                shared.keys() == outside.keys() and all(torch.equal(v, outside[k]) for k, v in shared.items()),
                "Reader drift",
            )
            models[h, s, t] = model
    # The expanded paths share reader tensors. Finish CPU comparisons before moving any path.
    for (h, s, t), model in models.items():
        prior = ref["records"][h][s]["trace"][str(t)]
        require(native(model.cuda(), x, y) == prior["native"], "Native drift")
    return models


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(REFERENCE)
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    require(len(y) == 2400 and digest(x.cpu()) == ref["prompts"] and digest(y.cpu()) == ref["labels"], "Panel drift")
    models = load_models(a, ref, x, y)
    before = {k: _fingerprint(v) for k, v in models.items()}
    print("Verified", len(models), "frozen models and native controls", flush=True)
    records = {}
    for name, left, right in comparisons():
        refs = [ref["records"][h][s]["trace"][str(t)] for h, s, t in (left, right)]
        result = evaluate([models[left], models[right]], x, y, KEYS)
        require(result["native"] == refs[1]["native"], "Native mismatch")
        cells = {k.replace(".", ""): {m: v[m] for m in ("D", "aligned", "groups")} for k, v in result["cells"].items()}
        for bit, prior in zip("01", refs, strict=True):
            own = result["cells"][bit + "." + bit * 4]
            require(all(own[k] == v for k, v in prior["corrected"].items()), "Corrected counts drift")
        identity(cells, refs)
        row = dict(a=left, b=right, cells=cells, **decompose(cells))
        if name in FOCAL:
            row["recurrence"] = recurrence(cells)
        records[name] = row
        print(name, row["delta"], row["contributions"], flush=True)
    require(before == {k: _fingerprint(v) for k, v in models.items()}, "Frozen model changed")
    save(a.report, dict(source_plan=LOCK, prompts=ref["prompts"], labels=ref["labels"], parts=PARTS, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "rescue", "replay", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
