"""Frozen identity, routing, value and relational-load diagnostics for the v6.4 panel."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories
from .v62 import Context6
from .v63_expand import PLAN, name
from .v63_gain import path
from .v63_trace import scalar
from .v64_curriculum import pools
from .v64_eval import CONDITIONS, DEPTH, prompts
from .v64_train import PIN_64, label
from .v65_panels import conflict, load_panels, routes, twin


def identity(vectors, ids):
    """Nearest demonstration and mean cosine gap, separately for each cue and the pair."""
    result = {}
    for stage, x in vectors.items():
        scores = []
        for slot in (1, 2):
            query = slot + 60
            candidates = x[:, slot:60:5]
            sim = F.cosine_similarity(x[:, query : query + 1], candidates, dim=-1)
            same = ids[:, slot:60:5] == ids[:, query : query + 1]
            scores.append((sim, same))
        scores.append((scores[1][0], scores[0][1] & scores[1][1]))
        for key, (sim, same) in zip(("a", "b", "pair"), scores, strict=True):
            gap = (sim * same).sum(1) / same.sum(1) - (sim * ~same).sum(1) / (~same).sum(1)
            # Fraction of correct neighbors across exact ties, including repeated raw rows.
            winners = sim == sim.amax(1, keepdim=True)
            hit = (same & winners).sum(1) / winners.sum(1)
            result[f"{stage}_{key}"] = torch.stack((gap, hit), dim=1)
    return result


def encode(model, ids, trace_identity):
    """Cache the unmodified prefix. Collect the actual final attention row before the value read."""
    emb = model.embedder
    z = emb.embed(ids)
    pre = model.prelude(z, model.rope, is_causal=True)[0]
    x = model.transform(model.input_block, pre, "pre")
    rows = []
    out = model.core(x, DEPTH, trace=lambda depth, p: rows.append(p[:, -1]))
    (p,) = rows
    f = model.core.features(x)
    values = model.core.base.write(f).squeeze(-1)
    metrics = {}
    if trace_identity:
        metrics = identity(
            dict(
                E0=emb.base.emb(ids),
                E1=emb.extra.table(ids),
                combined=z,
                prelude=pre,
                input=x,
                local=f,
                match=model.core.match(f),
            ),
            ids,
        )
    return out, f[:, -1:], values, p, metrics


def decode(model, out):
    y = model.coda(out, model.rope, is_causal=True)[0]
    y = model.transform(model.output_block, y, "post")
    return model.embedder.project_logits(model.final_norm(y)[:, -1])


def intervene(model, prefix, f, context):
    """Replay just the final position of a depth Core with the supplied post-tanh scalar."""
    core = model.core.base
    h = f
    for _ in range(DEPTH):
        h = core.update(h + core.step(torch.cat((h, f, f * context[:, None, None]), -1)))
    return decode(model, torch.cat((prefix[:, :-1], core.output(h)), 1))


def readout(values, weights):
    return ((values * weights).sum(1) * values.size(1) ** 0.5).tanh()


def interventions(model, ids, trace_identity=False, donor=None):
    out, f, values, p, metrics = encode(model, ids, trace_identity)
    same, wrong = routes(ids)
    mass = p[:, 3:60:5]
    metrics["mass"] = (mass * same).sum(1)
    logits = {"natural": decode(model, out)}
    oracle = torch.zeros_like(p)
    oracle[:, 3:60:5] = same / same.sum(1, keepdim=True)
    ideal = readout(values, oracle)
    logits["oracle"] = intervene(model, out, f, ideal)
    if trace_identity:
        negative = torch.zeros_like(p)
        negative[:, 3:60:5] = wrong / wrong.sum(1, keepdim=True)
        partial = p.clone()
        partial[:, 3:60:5] = oracle[:, 3:60:5] * mass.sum(1, keepdim=True)
        for k, weights in (("wrong", negative), ("redirect", partial)):
            logits[k] = intervene(model, out, f, readout(values, weights))
        # Only the selected writes contribute under perfect routing. Earlier hidden states stay fixed.
        opposite = readout(twin(values), oracle)
        metrics["value_change"] = (ideal - opposite).abs()
        logits["swap"] = intervene(model, out, f, opposite)
        metrics["flip"] = logits["swap"].argmax(1) != logits["oracle"].argmax(1)
        if donor is not None:
            writes, attention = donor.unbind(1)
            logits["familiar_values"] = intervene(model, out, f, readout(writes, oracle))
            # Cross the two factors in the natural final read, keeping the recipient's
            # query features and all prefix states fixed. Neither forward sees labels.
            for k, v, weights in (
                ("donor_attention", values, attention),
                ("donor_writes", writes, p),
                ("donor_context", writes, attention),
            ):
                logits[k] = intervene(model, out, f, readout(v, weights))
    return logits, metrics, torch.stack((values, p), 1)


def score(logits, target):
    i = torch.arange(len(target), device=target.device)
    other = twin(target)
    winner = logits.argmax(1)
    return torch.stack((winner == target, winner == other, logits[i, target] - logits[i, other]), 1)


def summarize(batches, group):
    result = {}
    for k, chunks in batches.items():
        x = torch.cat(chunks)
        if x.ndim == 1:
            result[k] = scalar(x)
        elif x.size(1) == 2:
            result[k] = [scalar(t) for t in x.T]
        else:
            hit, other, margin = x.T
            result[k] = dict(
                words=int(hit.sum()),
                pairs=int(hit.reshape(-1, 2).all(1).sum()),
                groups=int(hit.reshape(-1, group).all(1).sum()),
                opposite=int(other.sum()),
                margin=scalar(margin),
            )
    return result


@torch.inference_mode()
def panel(model, ids, targets, *, full=False, donor=None, conflicts=False):
    batches = defaultdict(list)
    reads = []
    device = next(model.parameters()).device
    for i in range(0, len(ids), 96):
        sl = slice(i, i + 96)
        x, y = ids[sl].to(device), targets[sl].to(device)
        logits, metrics, read = interventions(model, x, full, None if donor is None else donor[sl])
        reads.append(read)
        if conflicts:
            for k, last in (("early", False), ("late", True)):
                h = model.forward_hidden(conflict(x, last), num_loops=DEPTH)[0]
                logits[k] = model.embedder.project_logits(h[:, -1])
        for k, z in logits.items():
            batches[k].append(score(z, y))
        for k, v in metrics.items():
            batches[k].append(v)
    return summarize(batches, 8 if full else 10), torch.cat(reads)


def evaluate(system, ref, questions, loads):
    meta = system.metadata()
    require(meta["seed"] == ref["reader"] and meta["variant"] == "depth", "Wrong lineage or architecture")
    require(meta["fingerprint"] == ref["fingerprint"], "Checkpoint drift")
    model = path(system, 5).eval()
    before = _fingerprint(model)
    model.cuda()
    inputs, labels = questions
    original, donor = panel(model, inputs["original"], labels, full=True, conflicts=True)
    held, _ = panel(model, inputs["held"], labels, full=True, donor=donor)
    for surface, stats in (("original", original), ("held", held)):
        baseline = ref["probes"][f"{surface}_rule"]
        require(all(stats["natural"][k] == baseline[k] for k in ("words", "pairs", "groups")), "Replay drift")
        require(abs(stats["mass"] - baseline["match"]) < 1e-6, "Attention drift")
    load = {k: panel(model, *data)[0] for k, data in loads.items()}
    model.cpu()
    require(_fingerprint(model) == before and system.metadata() == meta, "Scoring changed weights")
    return dict(
        reader=ref["reader"], seed=ref["seed"], fingerprint=meta["fingerprint"], original=original, held=held, load=load
    )


def run(a):
    require(not a.dest.exists(), "Existing scorecard")
    tok = load(a.tokenizer)
    summary = read(a.trials / "summary.json")
    plan = read(PIN_64)
    require(summary["plan"] == plan and summary["gain"] == 0.625 and summary["depth"] == DEPTH, "Protocol drift")
    train, held = pools(tok, stories(tok, a.cache, confirmation=True)[0])
    require(digest(train) == plan["train_pool"] and digest(held) == plan["held_pool"], "Vocabulary drift")
    questions = prompts(tok, train, held)
    require({k: digest(x) for k, x in questions[0].items()} == summary["prompts"], "Prompt drift")
    require(digest(questions[1]) == summary["labels"], "Target drift")
    loads = load_panels(tok)
    records = {}
    for arm in CONDITIONS:
        records[arm] = []
        for (reader, seed), ref in zip(PLAN, summary["records"][arm], strict=True):
            require((reader, seed, arm) == (ref["reader"], ref["seed"], ref["arm"]), "Seed or arm drift")
            source = a.control / f"{name(seed)}.pt" if arm == "control" else a.trials / f"{label(seed, arm)}.pt"
            record = evaluate(Context6.load(source), ref, questions, loads)
            records[arm].append(record)
            print(
                arm,
                seed,
                "held natural / perfect routing",
                record["held"]["natural"],
                record["held"]["oracle"],
                flush=True,
            )
    save(
        a.dest,
        dict(
            depth=DEPTH,
            gain=0.625,
            prompts=summary["prompts"],
            labels=summary["labels"],
            loads={k: [digest(x), digest(y)] for k, (x, y) in loads.items()},
            records=records,
        ),
    )
    print("24 frozen checkpoints verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("tokenizer", "cache", "control", "trials", "dest"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
