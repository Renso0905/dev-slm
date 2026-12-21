"""Trace the archived context branches and the actual ancestors of the balanced Core."""

from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_attention import make
from .context_play import plays
from .efficiency import vocabulary_loss
from .interaction_probe import complete
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_balanced import Balanced6
from .v6_probe import NEW, battery_rows
from .v6_train import stories
from .v62 import Context6
from .v62_eval import matching_outcomes
from .v63_audit import HISTORY, half, parser
from .wheel_probe import measure
from .wheels import LOOPS

STAGES = (
    ("attention", "previous", "context_transfer"),
    ("review", "previous", "context_transfer"),
    ("agreement", "interactions", "interactions"),
    ("mixed", "formats", "formats"),
    ("balanced", "balanced", "balance"),
)


def checkpoints(a, seed):
    model, _, _ = make(a.root, a.wheels, seed, "review")
    initial = _fingerprint(model)
    yield "wheel_match_init", model
    for name, folder, report in STAGES:
        pin = read(Path(f"reports/bi_liquid_{report}.json"))["seeds"][str(seed)]["arms"][name]
        # Both short attention and extended rehearsal start at the same new matcher.
        source = initial if folder == "previous" else _fingerprint(model)
        fit = read(getattr(a, folder) / f"{seed}.{name}.json")
        require(fit["start"] == source and fit["fingerprint"] == pin["fingerprint"], "Wrong stage predecessor")
        state = torch.load(getattr(a, folder) / f"{seed}.{name}.pt", map_location="cpu", weights_only=True)
        model.core.load_state_dict(state, strict=True)
        require(_fingerprint(model) == pin["fingerprint"], "Wrong checkpoint")
        yield name, model


def distribution(raw, scale=6):
    q = F.normalize(raw.float(), dim=-1)
    k = F.pad(q[:, :-1], (0, 0, 1, 0))
    return (scale * (q[:, -1:] @ k.mT)).softmax(-1).squeeze(1)


def entropy(p):
    return -torch.special.xlogy(p, p).sum(-1)


def masses(p, mask):
    outcomes = p[:, 3:60:5]
    same = (outcomes * mask).sum(-1)
    other = (outcomes * ~mask).sum(-1)
    return dict(match=same, other_outcomes=other, elsewhere=1 - same - other)


@torch.no_grad()
def observe(model, ids, depth=LOOPS):
    saved = []
    hook = model.core.match.register_forward_hook(lambda m, args, y: saved.append(y))
    try:
        h = model.forward_hidden(ids, num_loops=depth)[0]
    finally:
        hook.remove()
    scale = model.core.match_scale() if hasattr(model.core, "match_scale") else 6
    return model.embedder.project_logits(h[:, -1]), distribution(saved[0], scale)


def scalar(x):
    return round(x.detach().float().mean().item(), 7)


def probe_grads(model, rows, params):
    h = model.forward_hidden(rows[:, :-1], num_loops=LOOPS)[0]
    loss = vocabulary_loss(model, h, rows[:, 1:], 0)
    grads = torch.autograd.grad(loss, list(params.values()))
    return {name: scalar(g.norm()) for name, g in zip(params, grads, strict=True)}


def trace(model, tok, primary, story, probes):
    diagnostics = []
    for rows, ids in primary:
        logits, p = observe(model, ids)
        labels = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows], device=ids.device)
        opposite = labels.view(-1, 2).flip(1).flatten()
        idx = torch.arange(len(labels), device=ids.device)
        margin = logits[idx, labels] - logits[idx, opposite]
        words = logits.argmax(-1)
        diagnostics.append(
            dict(
                **masses(p, matching_outcomes(rows).to(p.device)),
                game_entropy=entropy(p),
                correct=words == labels,
                opposite=words == opposite,
                margin=margin,
            )
        )
    full = {k: torch.cat([row[k] for row in diagnostics]) for k in diagnostics[0]}
    row = {k: scalar(v) for k, v in full.items()}
    for key in ("correct", "opposite"):
        row[key] = int(full[key].sum())
    row["case_margins"] = [scalar(x) for x in full["margin"].view(-1, 4, 2).unbind(1)]
    row["story_entropy"] = scalar(entropy(observe(model, story)[1]))
    params = dict(match=model.core.match.weight, write=model.core.base.write.weight)
    row["norm"] = {k: scalar(v.norm()) for k, v in params.items()}
    row["grad"] = {k: probe_grads(model, v, params) for k, v in probes.items()}
    return row


@torch.inference_mode()
def transfer(a, seed, tok, rows):
    """Identical demonstrations, permutations and answer labels across surface rewrites."""
    result = {}
    for arm in ("6M", "control", "depth"):
        system = (
            Balanced6.load(a.six / f"{seed}.6M.mixed.pt")
            if arm == "6M"
            else Context6.load(a.context / f"{seed}.v62.{arm}.pt")
        )
        pin = read(HISTORY)["seeds"][str(seed)][arm]
        require(system.metadata()["fingerprint"] == pin["fingerprint"], "Transfer model drift")
        for label, model in ((arm, system.neural), (arm + "_half", half(system))):
            model.cuda()
            for depth in (2, 4) if arm != "6M" else (4,):
                result[f"{label}_{depth}"] = transfer_panel(model, tok, rows, depth)
            model.cpu()
    return result


@torch.inference_mode()
def transfer_panel(model, tok, rows, depth):
    record = {}
    for key in ("original", "new_words", "BXA", "BAX"):
        trials = rows[key]
        ids = torch.tensor([tok.encode(r.prompt) for r in trials], device="cuda")
        logits, p = observe(model, ids, depth)
        mask = outcome_mask(ids)
        require(torch.equal(mask.cpu(), matching_outcomes(rows["original"])), "Unpaired surfaces")
        hits = measure(trials, logits.argmax(-1).tolist(), [False] * len(trials), tok)
        record[key] = dict(groups=sorted(complete(hits)), words=hits["first"], match=scalar(masses(p, mask)["match"]))
    return record


def outcome_mask(ids):
    # On all four surfaces the same two positions in every move and the question hold the cues.
    # Each source belongs to a disjoint wheel from the query. Count both shared cue positions.
    moves = ids[:, :60].reshape(-1, 12, 5)
    return (moves[:, :, :3] == ids[:, None, -3:]).sum(-1) == 2


def run(a):
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache, confirmation=True)
    rows = battery_rows(tok)
    primary = [(rows[k], torch.tensor([tok.encode(r.prompt) for r in rows[k]], device="cuda")) for k in NEW]
    story = held["fresh"][:, :63].cuda()
    probes = dict(game=plays(tok, 630000, 1)["coherent"][0].cuda(), story=text[0].cuda())
    result = {}
    for seed in SEEDS:
        result[seed] = {}
        for name, model in checkpoints(a, seed):
            before = _fingerprint(model)
            row = trace(model.cuda(), tok, primary, story, probes)
            model.cpu()
            require(before == _fingerprint(model), "Probe modified model")
            result[seed][name] = row
            print(seed, name, row, flush=True)
        expected = read(HISTORY)["seeds"][str(seed)]["prior"]
        require(
            abs(row["match"] - expected["mass"]["1"]) < 1e-6
            and row["correct"] == expected["correct"]
            and row["opposite"] == expected["opposite"],
            "Parent diagnostic drift",
        )
        result[seed]["transfer"] = transfer(a, seed, tok, rows)
    save(a.dest, result)


if __name__ == "__main__":
    run(parser().parse_args())
