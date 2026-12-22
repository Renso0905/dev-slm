"""Frozen developmental replay scoring with an independent fixed evidence read."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v63_trace import scalar
from .v65 import decode, encode, intervene, readout, score
from .v65_evidence import coding, counts, development_panels, evidence
from .v65_seed import ARCHIVE
from .v68_panel import panel
from .v68_receiver import checkpoint, evaluate, receiver
from .v68b_eval import cache, response
from .v68h import identity
from .v68i_rules import reciprocal
from .v68j_rules import LATE, decisions, summarize
from .v68j_train import LOCK, PRIOR, codes, plan, sources, validate

PROBE = Path("reports/bi_liquid_v68g.json")
SWAPS = ("0000", "1111", "0010", "1101", "0110", "1001")


def check(row, ref):
    require(all(row[k] == ref[k] for k in ("native", "corrected", "reversed", "aligned", "D")), "Behavior drift")


@torch.inference_mode()
def measure(model, batches, y, direction, background=None):
    # The reference supplies scalar, prefix and projection. The two variable
    # indices select either the entry or the current question and recurrence.
    rows = defaultdict(list)
    for i, (ids, same, mask, anchor, fixed) in enumerate(batches):
        target = y[96 * i : 96 * (i + 1)]
        current = encode(model, ids, False)
        out, f, values = current[:3]
        c = readout(values, mask)
        unit = torch.ones_like(c)
        pos, neg, plus, minus = (score(intervene(model, out, f, t), target) for t in (c, -c, unit, -unit))
        rows["writes"].append(evidence(values, same)[0])
        rows["pref"].append(plus[:, 2] - minus[:, 2])
        rows["D"].append(response((pos, neg)))
        rows["corrected"].append(pos[:, 0])
        rows["reversed"].append(neg[:, 0])
        rows["native"].append(score(decode(model, out), target)[:, 0])
        if background is None:
            continue
        probe, entry, initial = background
        models = [probe, entry, model]
        states = [anchor, initial[i][3], current]
        for key in ("00", "01", "10", "11"):
            q, r = map(int, key)
            code = f"0{1 + q}{1 + r}0"
            logits = [receiver(models, states, code, t)[0] for t in (fixed, -fixed)]
            if model is probe:
                require(
                    all(torch.equal(v, intervene(model, out, f, t)) for v, t in zip(logits, (c, -c), strict=True)),
                    "Fixed probe identity drift",
                )
            rows[key].append(response([score(v, target) for v in logits]))
    data = {k: torch.cat(v) for k, v in rows.items()}
    result = coding(data.pop("writes"), direction, data.pop("pref"))
    for k in ("corrected", "reversed", "native"):
        result[k] = counts(data.pop(k).bool())
    result["D"] = scalar(data.pop("D"))
    if background is not None:
        result["fixed"] = {k: scalar(v) for k, v in data.items()}
    return result


def exchange(entry, current, x, y, refs):
    result = evaluate([entry, current], x, y, SWAPS)
    require(result["native"] == refs[1]["native"], "Swap native drift")
    cells = {k.replace(".", ""): {m: v[m] for m in ("D", "aligned", "groups")} for k, v in result["cells"].items()}
    identity(cells, refs)
    return dict(cells=cells, ratios=reciprocal(cells))


def grid(pair):
    for p in codes(1):
        yield p, (pair["start"],)
        for nr in codes(2):
            yield p + nr, (pair["start"] + 96, pair["end"])
            for f in codes(1):
                yield p + nr + f, tuple(map(int, LATE))


def score_pair(folder, pair, nodes, small, probe, panels, prior):
    x, y, direction, anchor, other = panels
    records, swaps = {}, {}
    reference = probe.state_dict()
    for key, ages in grid(pair):
        dest = folder / key
        require(read(dest / "verified.json") == nodes[key], "Replay metadata drift")
        records[key] = {}
        for age in ages:
            m = checkpoint(small, dest, age).cuda()
            state = m.state_dict()
            require(
                reference.keys() == state.keys()
                and all(torch.equal(v, state[k]) for k, v in reference.items() if not k.startswith("core.")),
                "Non-Core drift",
            )
            fp = _fingerprint(m)
            if len(key) == 1:
                entry = m
                entry_fp = fp
                initial = cache(entry, x)
            row = measure(m, anchor, y, direction, (probe, entry, initial))
            if len(key) == 1:
                require(len(set(row["fixed"].values())) == 1, "Entry identity drift")
                base = row
            require(row["fixed"]["00"] == base["fixed"]["11"], "Fixed background drift")
            if age == 2304:
                row["reassigned"] = measure(m, other, y, direction)
            if len(set(key)) == 1:
                ref = prior[str(sources(pair)[int(key[0])])]["672"]["trace"][str(age)]
                check(row, ref)
                if age == 2304:
                    check(row["reassigned"], ref["reassigned"])
            if age == pair["end"]:
                swaps[key] = exchange(entry, m, x, y, [base, row])
            require(_fingerprint(m) == fp and _fingerprint(entry) == entry_fp, "Replay model changed")
            records[key][str(age)] = row
        print(
            folder.name,
            key,
            ages,
            [(round(r["fixed"]["11"], 3), r["corrected"]["groups"]) for r in records[key].values()],
            flush=True,
        )
    return dict(records=records, swaps=swaps, stats=summarize(pair, records))


def reference_panels(a, spec):
    """Verify the shared v6.8J/K panel and fixed evidence reference."""
    inputs, y, direction = development_panels(a, read(ARCHIVE))
    x = inputs["held"]
    other, labels, _, _ = panel(a)
    hashes = dict(prompts=digest(x.cpu()), labels=digest(y.cpu()), reassigned=digest(other))
    require(len(y) == 2400 and hashes == spec["panel"] and digest(labels.cpu()) == hashes["labels"], "Panel drift")
    source = next(r for r in controls(a.rescue) if r["seed"] == spec["seed"])
    small = restore(a.root, a.rescue, source)
    ref = spec["probe"]
    age = ref["age"]
    archive = read(PROBE)["records"][ref["history"]][str(ref["stream"])]
    require(
        read(a.probe / "verified.json")["hashes"] == archive["hashes"]
        and archive["hashes"][str(age)] == ref["fingerprint"],
        "Probe drift",
    )
    probe = checkpoint(small, a.probe, age).cuda()
    before = _fingerprint(probe)
    anchor = cache(probe, x)
    control = measure(probe, anchor, y, direction, (probe, probe, anchor))
    check(control, archive["trace"][str(age)])
    require(set(control["fixed"].values()) == {control["D"]}, "Probe D mismatch")
    panels = x, y, direction, anchor, cache(probe, other.cuda())
    print("Verified probe and panels", control["D"], flush=True)
    return small, probe, panels, before, hashes, control


def run(a):
    spec = plan()
    meta = read(a.out / "verified.json")
    require(
        not a.report.exists() and meta["plan_sha256"] == LOCK and read(a.out / "plan.json") == spec,
        "Wrong plan or existing output",
    )
    prior = read(PRIOR)["records"]
    for name, pair in spec["pairs"].items():
        validate(pair, meta["trees"][name], meta["origin"], prior)
    small, probe, panels, before, hashes, control = reference_panels(a, spec)
    results = {}
    for name, pair in spec["pairs"].items():
        results[name] = score_pair(a.out / name, pair, meta["trees"][name], small, probe, panels, prior)
        require(_fingerprint(probe) == before, "Probe changed")
    answers = decisions({k: v["stats"] for k, v in results.items()})
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, control=control, pairs=results, decisions=answers))
    print(answers, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "probe", "out", "report"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
