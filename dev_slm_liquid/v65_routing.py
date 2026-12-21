"""Decompose routing on the six frozen remapping checkpoints and test source-wheel conventions."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v63_expand import PLAN
from .v63_gain import path
from .v63_trace import scalar
from .v65 import encode, intervene, readout, score, summarize
from .v65_panels import routes, twin
from .v65_seed import ARCHIVE, FOCUS, endpoint, prepare, signal
from .wheels import symbols


def weights(ids, p):
    """Isolate the effects of mass and relative preference among the three correct examples."""
    mask = torch.zeros_like(p)
    mask[:, 3:60:5] = routes(ids)[0]
    selected = p * mask
    mass = selected.sum(1, keepdim=True)
    outside = p - selected
    return {
        "natural": p,
        "within_only": selected,
        "normalized": selected / mass,
        "equal_only": mask * mass / 3,
        "equal_with_rest": outside + mask * mass / 3,
        "rest": outside,
        "oracle": mask / 3,
    }


def wheel_axis(context, sign, wheel):
    """Estimate the sign of the familiar direction separately on each source wheel."""
    correlation = torch.stack([(context * sign)[wheel == i].mean() for i in range(4)])
    return torch.where(correlation >= 0, 1, -1)[wheel]


def coding(c, sign, plus, minus, keys):
    """Compare the direction code with the response to two fixed, opposite inputs."""
    change = plus[:, 2] - minus[:, 2]
    write = c.sign() * sign
    response = change.sign() * sign
    by_key = {}
    for k, values in (("writer", write), ("response", response)):
        by_key[k] = [scalar(values[keys == j] > 0) for j in range(4)]
    return dict(
        by_key=by_key,
        positive=scalar(write > 0),
        prefer_positive=scalar(response > 0),
        reverses=scalar(c * twin(c) < 0),
        aligned=scalar(c * change > 0),
        effect=scalar(change.abs()),
        magnitude=scalar(c.abs()),
    )


@torch.inference_mode()
def trace(model, views, wheel, keys, sign, labels, donor):
    friendly, held = views
    contexts = defaultdict(list)
    states = []
    sweeps = defaultdict(list)
    for i in range(0, len(labels), 96):
        sl = slice(i, i + 96)
        x = held[sl].cuda()
        a, b, v, p, _ = encode(model, friendly[sl].cuda(), False)
        contexts["familiar"].append(readout(v, p))
        out, q, v, p, _ = encode(model, x, False)
        for surface, prefix, query in (("familiar", a, b), ("held", out, q)):
            for fixed in (1, -1):
                unit = torch.full_like(sign[sl], fixed)
                sweeps[surface, fixed].append(score(intervene(model, prefix, query, unit), labels[sl]))
        states.append((out, q))
        for key, w in weights(x, p).items():
            contexts[key].append(readout(v, w))
    reads = {k: torch.cat(parts) for k, parts in contexts.items()}
    axis = wheel_axis(reads["familiar"], sign, wheel)
    by_wheel = {k: [scalar((reads[k] * sign)[wheel == i]) for i in range(4)] for k in ("familiar", "natural", "oracle")}
    expected = axis * sign
    stats = {k: signal(c, expected) for k, c in reads.items()}
    codes = {}
    for k in ("familiar", "natural", "oracle"):
        surface = "familiar" if k == "familiar" else "held"
        codes[k] = coding(reads[k], sign, torch.cat(sweeps[surface, 1]), torch.cat(sweeps[surface, -1]), keys)
    probes = dict(reads, unit=expected, reverse=-expected, inverted=-reads["oracle"])
    if donor is not None:
        probes["transfer"] = donor * axis
        probes["transfer_reverse"] = -donor * axis
    batches = defaultdict(list)
    for i, (out, q) in enumerate(states):
        sl = slice(i * 96, (i + 1) * 96)
        for k, c in probes.items():
            batches[k].append(score(intervene(model, out, q, c[sl]), labels[sl]))
    return dict(codes=codes, by_wheel=by_wheel, signal=stats, scores=summarize(batches, 8)), reads["oracle"] * axis


def run(a):
    require(not a.dest.exists(), "Existing scorecard")
    ref = read(ARCHIVE)
    panels, labels, sign = prepare(a, ref)
    rings = symbols(load(a.tokenizer))[0]
    source = panels["archive"][0][:, 0]
    familiar = panels["archive"][0]
    keys = torch.arange(4).repeat_interleave(2).repeat(300).cuda()
    require(torch.equal(familiar[:, -2:], familiar[:8:2, -2:][keys.cpu()]), "Key order changed")
    wheel = torch.stack([torch.isin(source, r) for r in rings]).long().argmax(0).cuda()
    require(torch.bincount(wheel).tolist() == [600] * 4, "Unbalanced sources")
    donor = None
    results = {}
    for i in sorted(range(len(PLAN)), key=lambda i: PLAN[i][1] != FOCUS):
        reader, seed = PLAN[i]
        old = ref["records"]["remap"][i]
        require((old["seed"], old["reader"]) == (seed, reader), "Wrong assignment")
        system, fp = endpoint(a, "remap", seed, reader, old, None)
        model = path(system, 5).eval()
        before = _fingerprint(model)
        result, values = trace(model.cuda(), panels["archive"], wheel, keys, sign, labels, donor)
        require(_fingerprint(model.cpu()) == before and system.metadata()["fingerprint"] == fp, "Changed weights")
        if seed == FOCUS:
            donor = values
        for k in ("natural", "oracle"):
            require(
                all(result["scores"][k][m] == old["held"][k][m] for m in ("words", "pairs", "groups")), "Replay drift"
            )
        results[seed] = result
        print(seed, result["by_wheel"], {k: v["groups"] for k, v in result["scores"].items()}, flush=True)
    save(a.dest, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "cache", "control", "trials", "dest"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
