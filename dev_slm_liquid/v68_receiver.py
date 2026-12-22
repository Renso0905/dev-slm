"""Frozen Bi-Liquid BACA receiver swaps. No optimization or training data generation."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v62 import Context6
from .v63_expand import PLAN, controls, restore
from .v63_gain import path
from .v63_trace import scalar
from .v64_eval import DEPTH
from .v65 import decode, encode, intervene, readout, score
from .v65_evidence import counts, development_panels
from .v65_panels import routes
from .v65_seed import ARCHIVE, FOCUS

PRIOR = Path("reports/bi_liquid_v65_evidence.json")
START, END = 1344, 1440
EARLY, LATE = "0000", "1111"


def receiver(models, states, key, c, passes=None):
    """Indices select prefix, final features, recurrent block and final projection respectively."""
    p, q, r, o = map(int, key)
    f = states[q][1]
    h = f
    hidden = []
    for source in passes if passes is not None else [r] * DEPTH:
        core = models[source].core.base
        h = core.update(h + core.step(torch.cat((h, f, f * c[:, None, None]), -1)))
        hidden.append(h[:, 0])
    final = models[o].core.base.output(h)
    out = torch.cat((states[p][0][:, :-1], final), 1)
    return decode(models[p], out), torch.stack(hidden, 1), final[:, 0]


def summarize(rows):
    hit, pos, neg, aligned, norm, distance = torch.cat(rows).T
    solved = hit.bool().view(-1, 8).all(1)
    return dict(
        **counts(hit.bool()),
        ids=solved.nonzero().flatten().tolist(),
        D=scalar((pos - neg) / 2),
        margin=scalar(pos),
        reverse=scalar(neg),
        aligned=scalar(aligned),
        output_norm=scalar(norm),
        hidden_gap=scalar(distance),
    )


def pass_cases():
    for bit in (0, 1):
        for i in range(DEPTH):
            yield str(bit) * 4, tuple(1 - bit if j == i else bit for j in range(DEPTH))


def inspect_batch(models, x, y, keys, sources, by_pass=False):
    states = [encode(m, x, False) for m in models[:2]]  # Extra donors supply recurrence only.
    mask = torch.zeros_like(states[0][3])
    same = routes(x)[0]
    require(bool((same.sum(1) == 3).all()), "Incorrect evidence count")
    mask[:, 3:60:5] = same / 3
    reads = [readout(state[2], mask) for state in states]
    unit = torch.ones_like(reads[0])
    rows = {}
    for key, passes in [(k, None) for k in keys] + (list(pass_cases()) if by_pass else []):

        def apply(c, key=key, passes=passes):
            return receiver(models, states, key, c, passes)

        pref = score(apply(unit)[0], y)[:, 2] - score(apply(-unit)[0], y)[:, 2]
        for source in sources:
            c = reads[source]
            logits, h, final = apply(c)
            rev, other, _ = apply(-c)
            if passes is None and key in (EARLY, LATE):
                i = int(key[0])
                reference = intervene(models[i], *states[i][:2], c)
                require(torch.equal(logits, reference), "Identity logits drift")
            pos = score(logits, y)
            neg = score(rev, y)
            gap = (h - other).norm(dim=-1)
            tag = f"{source}.{key}"
            if passes is not None:
                tag += "." + "".join(map(str, passes))
            rows[tag] = torch.stack((pos[:, 0], pos[:, 2], neg[:, 2], c * pref > 0, final.norm(dim=-1), gap[:, -1]), 1)
            if by_pass and passes is None and key in (EARLY, LATE):
                rows[tag + ".gap"] = gap
    rows["native"] = score(decode(models[1], states[1][0]), y)[:, 0]
    return rows


@torch.inference_mode()
def evaluate(models, x, y, keys, sources=(0, 1), by_pass=False):
    batches = defaultdict(list)
    for i in range(0, len(y), 96):
        sl = slice(i, i + 96)
        for tag, row in inspect_batch(models, x[sl], y[sl], keys, sources, by_pass).items():
            batches[tag].append(row)
    native = counts(torch.cat(batches.pop("native")).bool())
    gaps = {k: [scalar(col) for col in torch.cat(batches.pop(k)).T] for k in list(batches) if k.endswith(".gap")}
    return dict(native=native, gaps=gaps, cells={k: summarize(v) for k, v in batches.items()})


def checkpoint(small, folder, step):
    state = torch.load(folder / f"{step}.pt", map_location="cpu", weights_only=True)
    small.neural.core.load_state_dict(state, strict=True)
    fp = read(folder / "verified.json")["hashes"][str(step)]
    require(small.metadata()["fingerprint"] == fp, "Rehearsal fingerprint drift")
    return path(Context6.expand(small, "depth"), 5).eval()


def check(row, prior):
    require(all(row[k] == v for k, v in prior["corrected"].items()), "Corrected counts drift")
    require(row["aligned"] == prior["aligned"], "Agreement drift")


def factorial(small, folder, seed, x, y, ref):
    models = [checkpoint(small, folder, s) for s in (START, END)]
    a, b = [m.state_dict() for m in models]
    require(all(torch.equal(a[k], b[k]) for k in a if not k.startswith("core.")), "Decoder drift")
    before = [_fingerprint(m) for m in models]
    keys = ["".join(bits) for bits in product("01", repeat=4)]
    result = evaluate([m.cuda() for m in models], x, y, keys, by_pass=seed == FOCUS)
    require(before == [_fingerprint(m.cpu()) for m in models], "Model changed during analysis")
    cells = result["cells"]
    prior = ref["records"][str(seed)]["early"]
    for bit, step in enumerate((START, END)):
        check(cells[f"{bit}." + str(bit) * 4], prior[str(step)])
    if seed == FOCUS:
        for s, r in product(range(2), repeat=2):
            w, z = ("early", "late")[s], ("early", "late")[r]
            row = cells[f"{s}." + str(r) * 4]
            require(all(row[k] == v for k, v in ref["swaps"][f"{w}.{w}.{z}"].items()), "Swap drift")
    return result


def run(a):
    require(not a.report.exists(), "Existing report")
    ref = read(PRIOR)
    inputs, y, _ = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    sources = {r["seed"]: r for r in controls(a.rescue)}
    records = {}
    for reader, seed in sorted(PLAN, key=lambda pair: pair[1] != FOCUS):
        small = restore(a.root, a.rescue, sources[seed])
        folder = a.replay / str(seed)
        row = factorial(small, folder, seed, x, y, ref)
        records[seed] = row
        print(seed, {k: v["D"] for k, v in row["cells"].items()}, flush=True)
    save(a.report, dict(records=records, prompts=ref["prompts"]["held"], labels=ref["labels"]))


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for arg in ("tokenizer", "cache", "root", "rescue", "replay", "report"):
        parser.add_argument(arg, type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments(__doc__))
