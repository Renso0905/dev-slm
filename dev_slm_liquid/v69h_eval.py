"""Run v6.9G's two deterministic weighting methods on shuffled, paired panels."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v69d_eval import packed, snapshots
from .v69d_rules import design as prior
from .v69g_eval import final_masks, predict, weights
from .v69h_panels import panels
from .v69h_rules import LOCK, decisions, design


def masks(ids, balanced):
    # G checks a third sampled mask. Its priorities do not affect the two deterministic methods.
    rank = torch.arange(ids.size(1), device=ids.device).expand_as(ids)
    raw = weights(ids, rank)
    final = final_masks(ids, rank, raw)
    require(torch.equal(final["starts"], final["rows"]) == balanced, "Unexpected frequency profile")
    return tuple({k: group[k] for k in ("rows", "starts")} for group in (raw, final))


@torch.inference_mode()
def measure(models, ids, y, balanced):
    hits = {k: defaultdict(list) for k in models}
    for start in range(0, len(y), 192):
        sl = slice(start, start + 192)
        x = ids[sl]
        raw, final = masks(x, balanced)
        for k, (model, _) in models.items():
            for name, pred in predict(model, x, raw, final).items():
                hits[k][name].append(pred == y[sl])
    return {k: {m: packed(torch.cat(v)) for m, v in methods.items()} for k, methods in hits.items()}


def evaluate(spec, models, inputs, y):
    print("Verified", len(models), "snapshots and", len(inputs), "orders", flush=True)
    records = {k: {str(t): {o: {} for o in inputs} for t in spec["ages"]} for k in spec["models"]}
    y = y.cuda()
    for order, assignments in inputs.items():
        for name, ids in assignments.items():
            scores = measure(models, ids.cuda(), y, name == "222")
            for (seed, age), (model, fp) in models.items():
                require(_fingerprint(model) == fp, "Model changed")
                records[seed][age][order][name] = scores[seed, age]
            print(order, name, len(scores), "verified", flush=True)
    return records, decisions(records, spec)


def run(a):
    require(not a.report.exists(), "Use a fresh output")
    spec = design()
    inputs, y, hashes = panels(a, spec)
    require(hashes == spec["panel"], "Question drift")
    models = snapshots(a, prior())
    records, result = evaluate(spec, models, inputs, y)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, records=records, decisions=result))
    print("Reliability", result["passed"]["reliable"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "rescue", "cache", "origin", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
