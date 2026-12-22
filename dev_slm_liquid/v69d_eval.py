"""Frozen causal retrieval from visible token IDs at every position, without training."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .pass_report import require
from .pass_train import save
from .v5_report import read
from .v63_expand import controls, restore
from .v64_eval import DEPTH
from .v65 import decode, intervene, readout
from .v65_align import continuations
from .v65_evidence import counts
from .v65_panels import routes
from .v68_receiver import checkpoint
from .v68k_train import locked
from .v69d_panels import panels
from .v69d_rules import LOCK, archive, check, decisions, design


def causal_reads(ids, writes, native):
    """Position i sees only earlier suffixes with a continuation at or before i."""
    length = torch.arange(1, ids.shape[1] + 1, device=ids.device).view(1, -1, 1)
    masks = continuations(ids)
    reads = {}
    for name in ("single", "lookup"):
        mask = next(masks)
        n = mask.sum(-1, keepdim=True)
        read = ((mask @ writes) * length.sqrt() / n.clamp_min(1)).tanh()
        reads[name] = torch.where(n > 0, read, native)
    reads["blend"] = torch.lerp(native, reads["lookup"], 0.75)
    return reads, mask[:, -1]


def replay(core, f, c):
    h = f
    for _ in range(DEPTH):
        h = core.update(h + core.step(torch.cat((h, f, f * c), -1)))
    return core.output(h)


def predict(model, ids, *, matches=3):
    """Run all automatic routes before constructing the diagnostic evidence mask."""
    pre = model.prelude(model.embedder.embed(ids), model.rope, is_causal=True)[0]
    x = model.transform(model.input_block, pre, "pre")
    weights = []
    out = model.core(x, DEPTH, trace=lambda depth, p: weights.append(p))
    (p,) = weights
    core = model.core.base
    features = model.core.features(x)
    writes = core.write(features).float()
    length = torch.arange(1, ids.shape[1] + 1, device=ids.device).view(1, -1, 1)
    native = ((p @ writes) * length.sqrt()).tanh()
    require(torch.equal(replay(core, features, native), out), "Native replay drift")
    routes_auto, pair = causal_reads(ids, writes, native)
    logits = {"native": decode(model, out)}
    for name, c in routes_auto.items():
        logits[name] = decode(model, replay(core, features, c))

    # Audit the final visible key against the separate C diagnostic. No oracle enters the automatic routes.
    same = routes(ids)[0]
    mask = torch.zeros_like(pair)
    mask[:, 3:60:5] = same / matches
    require((pair.sum(-1) == matches).all() and torch.equal(pair / matches, mask), "Final selection mismatch")
    values = writes.squeeze(-1)
    corrected = readout(values, mask)
    last = features[:, -1:]
    logits["corrected"] = intervene(model, out, last, corrected)
    logits["reversed"] = intervene(model, out, last, -corrected)
    visible = readout(values, pair / pair.sum(-1, keepdim=True))
    require(torch.equal(intervene(model, out, last, visible), logits["corrected"]), "Final read mismatch")
    require(torch.isfinite(torch.stack(list(logits.values()))).all(), "Nonfinite logits")
    return {k: v.argmax(1) for k, v in logits.items()}


def packed(hit):
    groups = hit.reshape(300, 8).all(1).nonzero().flatten().tolist()
    return dict(**counts(hit), mask=f"{sum(1 << i for i in groups):075x}")


@torch.inference_mode()
def score(model, ids, y, *, matches=3):
    hits = defaultdict(list)
    for start in range(0, len(ids), 96):
        sl = slice(start, start + 96)
        for name, words in predict(model, ids[sl], matches=matches).items():
            hits[name].append(words == y[sl])
    return {k: packed(torch.cat(rows)) for k, rows in hits.items()}


def snapshots(a, spec):
    replay = locked(Path("reports/bi_liquid_v69c_replay.json"), spec["replay_sha256"])["records"]
    source = next(row for row in controls(a.rescue) if row["parent"] == spec["reader"])
    small = restore(a.root, a.rescue, source)
    models = {}
    for key, ages in spec["models"].items():
        folder = a.origin / key / spec["schedule"]
        meta = read(folder / "verified.json")
        require(meta == replay[key][str(spec["reader"])][spec["schedule"]], "Model provenance drift")
        for age, fp in ages.items():
            require(meta["hashes"][age] == fp, "Wrong checkpoint")
            model = deepcopy(checkpoint(small, folder, int(age))).cuda().requires_grad_(False)
            models[key, age] = model, _fingerprint(model)
    return models


def run(a):
    spec = design()
    require(not a.report.exists() and spec["depth"] == DEPTH and spec["gain"] == 0.625, "Wrong depth, gain or output")
    prior = archive(spec)
    inputs, y, hashes = panels(a, spec["seeds"])
    require(hashes == spec["panel"], "Panel mismatch")
    models = snapshots(a, spec)
    print("Verified frozen snapshots and prompts", len(models), len(inputs), flush=True)
    records = {key: defaultdict(dict) for key in spec["models"]}
    y = y.cuda()
    for name, ids in inputs.items():
        ids = ids.cuda()
        for (key, age), (model, fp) in models.items():
            row = score(model, ids, y)
            require(_fingerprint(model) == fp, "Model changed")
            if name == "held":
                check(row, prior[key][spec["schedule"]][age])
            records[key][name][age] = row
            print(name, key, age, "verified", flush=True)
    result = decisions(records, spec, prior)
    save(a.report, dict(plan_sha256=LOCK, panel=hashes, records=records, decisions=result))
    print("Held", result["held"], "transfer", result["transfer"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "rescue", "cache", "origin", "report"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
