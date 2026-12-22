"""v6.9F presentation and fixed-prefix interventions on the same frozen 1703 snapshots."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v65 import decode, encode, intervene, readout
from .v65_panels import routes
from .v69d_eval import packed, predict, snapshots
from .v69d_rules import design as prior
from .v69f_panels import MATCHES, READS, panels
from .v69f_rules import LOCK, decisions, design


def selections(ids, pos):
    """Position metadata is only for post-hoc reads of the five-match control."""
    writes = pos * 5 + 3
    mask = torch.zeros_like(ids, dtype=torch.float32)
    all_five = mask.scatter(1, writes, 1.0)
    require(torch.equal(all_five[:, 3:60:5], routes(ids)[0]) and (all_five.sum(1) == 5).all(), "Common role drift")
    return {k: mask.scatter(1, writes[:, list(which)], 1.0) / len(which) for k, which in READS.items()}


def selective(model, ids, pos, base):
    prefix, last, values, _, _ = encode(model, ids, False)
    require(torch.equal(decode(model, prefix).argmax(1), base["native"]), "Prefix replay drift")
    result = {}
    for name, weights in selections(ids, pos).items():
        logits = intervene(model, prefix, last, readout(values, weights))
        require(torch.isfinite(logits).all(), "Nonfinite read intervention")
        result[name] = logits.argmax(1)
    return result


@torch.inference_mode()
def measure(model, ids, y, pos, name, spec):
    hits = defaultdict(list)
    for start in range(0, len(y), 96):
        sl = slice(start, start + 96)
        words = predict(model, ids[sl], matches=MATCHES[name])
        responses = {m: words[m] for m in spec["routes"]}
        if name == "common":
            responses.update(selective(model, ids[sl], pos[sl], responses))
        for method, pred in responses.items():
            hits[method].append(pred == y[sl])
    return {m: packed(torch.cat(v)) for m, v in hits.items()}


def run(a):
    require(not a.report.exists(), "Use a new output")
    spec = design()
    inputs, y, pos, hashes = panels(a, spec["seed"])
    require(hashes == spec["panel"], "Question drift")
    models = snapshots(a, prior())
    print("Verified", len(models), "snapshots and", len(inputs), "panels", flush=True)
    records = {k: {str(t): {} for t in spec["ages"]} for k in spec["models"]}
    y, pos = y.cuda(), pos.cuda()
    for name, ids in inputs.items():
        ids = ids.cuda()
        for (seed, age), (model, fp) in models.items():
            records[seed][age][name] = measure(model, ids, y, pos, name, spec)
            require(_fingerprint(model) == fp, "Model changed")
            print(name, seed, age, "verified", flush=True)
    result = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, records=records, decisions=result))
    print("Decision", result["conclusion"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "rescue", "cache", "origin", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
