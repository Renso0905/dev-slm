"""Replay ungated controls, then compare open and confidence-gated retrieval on paired panels."""

from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_audit import HISTORY, evaluate, panels
from .v63_expand_eval import scores
from .v63_trace import scalar
from .v64_eval import DEPTH, prompts
from .v65_align import BRANCHES, FOLLOWUP, base_digest, parser
from .v65_align_eval import natural, restore
from .v65_gate import originals, setup
from .v65_seed import ARCHIVE, prepare


def controls(first, extra, replication, key, arm):
    if key in first["records"]:
        return dict(first["records"][key][arm], new=extra["records"][key][arm]["new"])
    return replication["records"][key][arm]


def paired(before, after):
    require(before.shape == after.shape == (300,), "Incomplete paired panel")
    return dict(lost=int((before & ~after).sum()), gained=int((~before & after).sum()))


@torch.inference_mode()
def probe(model, x, labels):
    observed = []
    hook = None
    if hasattr(model.core, "gate"):

        def capture(module, args, output):
            observed.append(output[:, -1, 0].clone())

        hook = model.core.gate.register_forward_hook(capture)
    try:
        result, solved = natural(model, x, labels, return_groups=True)
    finally:
        if hook is not None:
            hook.remove()
    if observed:
        g = torch.cat(observed)
        require(g.shape == labels.shape and bool(((g >= 0) & (g <= 1)).all()), "Invalid gate")
        result.update(mean_gate=scalar(g), closed=int((g == 0).sum()), full=int((g == 1).sum()))
    return result, solved


def experiment(a):
    tok, stories_held, train, new, _, config = setup(a)
    require(read(a.dest / "config.json") == config, "Gate or practice drift")
    archived = read(ARCHIVE)
    views, labels, _ = prepare(a, archived)
    batches, other = prompts(tok, train, new)
    inputs = dict(
        familiar=views["archive"][0], held=views["archive"][1], reordered=views["reordered"][1], new=batches["held"]
    )
    first, extra, replication = (
        read(Path(f"reports/bi_liquid_v65_{s}.json")) for s in ("align", "suffix", "replication")
    )
    require(
        torch.equal(labels.cpu(), other)
        and digest(new) == extra["pool"] == replication["pool"]
        and digest(inputs["new"]) == extra["prompts"]
        and {k: [digest(x) for x in pair] for k, pair in views.items()} == first["prompts"]
        and config["practice"]["stream"] == first["practice"]["stream"] == replication["stream"],
        "Unpaired practice or panels",
    )
    hashes = {k: digest(x) for k, x in inputs.items()}
    inputs = {k: x.cuda() for k, x in inputs.items()}
    header = dict(**config, depth=DEPTH, gain=0.625, prompts=hashes, labels=digest(other))
    stats = header["practice"]["stats"]
    header["practice"]["stats"] = {k: v for k, v in stats.items() if k not in ("copy_pairs", "both_pairs")}
    return header, archived, inputs, labels, tok, stories_held, (first, extra, replication)


def switch(a, header, archived, inputs, labels):
    """Hold the signed coefficients fixed and flip only the gate for all four cue panels."""
    original = read(a.switch)
    require(all(original[k] == v for k, v in header.items()), "Changed experiment")
    records = {}
    for key, ref, base in originals(a, archived):
        row = {}
        for arm in BRANCHES:
            model, info = restore(base, ref["fingerprint"], a.dest, key, arm)
            require(info == original["records"][key][arm]["info"], "Changed branch")
            before = _fingerprint(model)
            model.core.gate.enabled = arm == "open"
            model.cuda()
            row[arm] = {}
            for panel, x in inputs.items():
                r, _ = probe(model, x, labels)
                opposite = "gated" if arm == "open" else "open"
                expected = original["records"][key][opposite][panel]
                require(all(r[k] == expected[k] for k in ("full", "closed", "mean_gate", "match")), "Gate drift")
                row[arm][panel] = {k: r[k] for k in ("words", "pairs", "groups")}
            require(_fingerprint(model.cpu()) == before, "Changed weights")
            print(key, "trained", arm, "tested", opposite, *[r["groups"] for r in row[arm].values()], flush=True)
        records[key] = row
    save(a.report, dict(**header, records=records))


def run(a):
    require(not a.report.exists(), "Existing scorecard")
    header, archived, inputs, labels, tok, stories_held, prior = experiment(a)
    if a.switch:
        return switch(a, header, archived, inputs, labels)
    primary, orders = panels(tok, stories_held, read(HISTORY))
    records = {}
    for key, ref, base in originals(a, archived):
        row = dict(reader=ref["reader"], seed=ref["seed"], source=ref["fingerprint"])
        baseline = {}
        for arm in ("base", FOLLOWUP, *BRANCHES):
            folder = a.dest if arm in BRANCHES else a.out
            model, info = restore(base, ref["fingerprint"], folder, key, arm)
            before = _fingerprint(model)
            result = {}
            if arm in BRANCHES:
                result["info"] = info
                result["standard"] = scores(evaluate(model, tok, stories_held, primary, orders, DEPTH)[0])
            else:
                # Replay all four transfer panels. Reuse the previous standard battery for controls.
                old = controls(*prior, key, arm)
                result["standard"] = old["standard"]
            model.cuda()
            for panel, x in inputs.items():
                r, solved = probe(model, x, labels)
                if arm not in BRANCHES:
                    require(r == old[panel], "Control replay drift")
                if arm == "base":
                    baseline[panel] = solved
                else:
                    r.update(paired(baseline[panel], solved))
                result[panel] = r
            require(_fingerprint(model.cpu()) == before and base_digest(model) == _fingerprint(base), "Scoring drift")
            row[arm] = result
            print(key, arm, *[result[k]["groups"] for k in inputs], result["standard"], flush=True)
        records[key] = row
    save(a.report, dict(**header, records=records))


if __name__ == "__main__":
    p = parser()
    p.add_argument("report", type=Path)
    p.add_argument("--switch", type=Path, help="Original scorecard for the inference-only gate swap")
    run(p.parse_args())
