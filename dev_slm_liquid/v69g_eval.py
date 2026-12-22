"""All-position causal weighting and native-prefix final-read checks."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v64_eval import DEPTH
from .v65 import decode, intervene, readout
from .v65_align import continuations
from .v65_panels import routes
from .v69d_eval import packed, replay, snapshots
from .v69d_rules import design as prior
from .v69g_panels import panels
from .v69g_rules import LOCK, decisions, design


def weights(ids, rank):
    """At time i only already visible continuations vote, including in frequency counts."""
    masks = continuations(ids)
    next(masks)
    rows = next(masks)
    # Write j follows the key at j-2,j-1. A key beginning at zero has no earlier symbol.
    source = F.pad(ids, (3, 0), value=-1)[:, : ids.size(1)]
    same = source[:, :, None] == source[:, None, :]
    counts = rows @ same.float()
    starts = rows / counts.clamp_min(1)
    preferred = same & (rank[:, :, None] < rank[:, None, :])
    sample = rows * ((rows @ preferred.float()) == 0)
    return dict(rows=rows, starts=starts, sample=sample)


def final_masks(ids, rank, raw):
    """Independent demonstration-level audit. These masks never drive automatic inference."""
    same = routes(ids)[0]
    sources = ids[:, 0:60:5]
    priorities = rank[:, 3:60:5]
    match = (sources[:, :, None] == sources[:, None, :]) & same[:, None, :]
    frequency = match.sum(2)
    minimum = torch.where(match, priorities[:, None, :], ids.size(1)).amin(2)
    selected = same & (priorities == minimum)
    require((selected.sum(1) == 3).all(), "Missing start")
    values = {"rows": same.float(), "starts": same.float() / frequency.clamp_min(1), "sample": selected.float()}
    result = {}
    for name, v in values.items():
        expected = torch.zeros_like(ids, dtype=torch.float32)
        expected[:, 3:60:5] = v
        require(torch.equal(raw[name][:, -1], expected), "Final selection drift")
        result[name] = expected / expected.sum(1, keepdim=True)
    return result


def context(raw, writes, native, scale):
    n = raw.sum(-1, keepdim=True)
    read = ((raw @ writes) * scale / n.clamp_min(1)).tanh()
    return torch.where(n > 0, read, native)


def predict(model, ids, raw, final):
    pre = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    x = model.transform(model.input_block, pre, "pre")
    trace = []
    out = model.core(x, DEPTH, trace=lambda depth, p: trace.append(p))
    (p,) = trace
    core = model.core.base
    features = model.core.features(x)
    writes = core.write(features).float()
    scale = torch.arange(1, ids.size(1) + 1, device=ids.device).view(1, -1, 1).sqrt()
    native = ((p @ writes) * scale).tanh()
    require(torch.equal(replay(core, features, native), out), "Native replay drift")
    logits = {"native": decode(model, out)}
    for name, w in raw.items():
        c = context(w, writes, native, scale)
        logits[name] = decode(model, replay(core, features, c))
    for name, w in final.items():
        scalar = readout(writes.squeeze(-1), w)
        logits["fixed_" + name] = intervene(model, out, features[:, -1:], scalar)
    if torch.equal(final["starts"], final["rows"]):
        require(torch.equal(logits["fixed_starts"], logits["fixed_rows"]), "Balanced final logits drift")
    require(torch.isfinite(torch.stack(list(logits.values()))).all(), "Nonfinite output")
    return {name: v.argmax(1) for name, v in logits.items()}


@torch.inference_mode()
def measure(models, ids, y, rank, balanced):
    hits = {k: defaultdict(list) for k in models}
    for start in range(0, len(y), 96):
        sl = slice(start, start + 96)
        x = ids[sl]
        raw = weights(x, rank[sl])
        final = final_masks(x, rank[sl], raw)
        require(torch.equal(final["starts"], final["rows"]) == balanced, "Unexpected frequency profile")
        for k, (model, _) in models.items():
            for name, pred in predict(model, x, raw, final).items():
                hits[k][name].append(pred == y[sl])
    return {k: {m: packed(torch.cat(v)) for m, v in methods.items()} for k, methods in hits.items()}


def run(a):
    require(not a.report.exists(), "Use a fresh output path")
    spec = design()
    inputs, y, rank, hashes = panels(a, spec)
    require(hashes == spec["panel"], "Input drift")
    models = snapshots(a, prior())
    print("Verified", len(models), "snapshots and", len(inputs), "panels", flush=True)
    records = {k: {str(t): {} for t in spec["ages"]} for k in spec["models"]}
    y, rank = y.cuda(), rank.cuda()
    for name, ids in inputs.items():
        scores = measure(models, ids.cuda(), y, rank, name == spec["gates"]["balanced"])
        for (seed, age), (model, fp) in models.items():
            require(_fingerprint(model) == fp, "Model changed")
            records[seed][age][name] = scores[seed, age]
        print(name, len(scores), "verified", flush=True)
    result = decisions(records, spec)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, records=records, decisions=result))
    print("Primary", result["passed"]["starts"], "broader", result["passed"]["broader"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "rescue", "cache", "origin", "report"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
