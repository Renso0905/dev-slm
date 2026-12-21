"""Run the six paired v6.3 matcher trials from pinned wheel checkpoints."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule

from .balance_memory import Sessions
from .balance_probe import PRIMARY, fresh
from .balance_report import LIVE
from .balance_train import stories
from .context_attention import make
from .context_play import plays
from .efficiency import vocabulary_loss
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import stories as evaluation_stories
from .v63_audit import HISTORY, evaluate, panels
from .v63_matcher import ARMS, LENGTHS, PAIRS, TARGETS, build, cue_gap, curriculum, monitor, optimizer, set_rates
from .v63_trace import entropy, masses, observe, probe_grads, scalar
from .wheels import LOOPS

PIN = Path("reports/bi_liquid_v63_matcher.json")
EVERY = 96


def assignments():
    # See each parent once before repeating it. Rotate which arm runs first.
    for i in range(2):
        for j, (parent, pair) in enumerate(PAIRS.items()):
            k = (i + j) % len(ARMS)
            yield parent, pair[i], ARMS[k:] + ARMS[:k]


def prepare_probe(tok, text, story, pin):
    ids, mask = monitor(tok)
    rows = [r for k in PRIMARY for r in fresh(k, seed=630100, split="screen")]
    require(digest(ids) == pin["monitor"] and ids.tolist() == [tok.encode(r.prompt) for r in rows], "Monitor drift")
    labels = torch.tensor([tok.encode(" " + r.answer)[0] for r in rows])
    return dict(
        ids=ids.cuda(),
        mask=mask.cuda(),
        labels=labels.cuda(),
        story=story[:, :63].cuda(),
        probes=dict(game=plays(tok, 630000, 1)["coherent"][0].cuda(), story=text[0].cuda()),
    )


def diagnostics(model, ids, mask, labels, story, probes):
    model.eval()
    captured = []
    hook = model.core.match.register_forward_hook(lambda m, args, y: captured.append(args[0]))
    try:
        logits, p = observe(model, ids)
    finally:
        hook.remove()
    other = labels.view(-1, 2).flip(1).flatten()
    idx = torch.arange(len(ids), device=ids.device)
    margins = logits[idx, labels] - logits[idx, other]
    words = logits.argmax(-1)
    good = (words == labels).view(len(PRIMARY), 12, 4, 2)
    params = dict(match=model.core.match.weight, write=model.core.base.write.weight)
    scale = float(model.core.match_scale().detach()) if hasattr(model.core, "temperature") else 6.0
    require(scale >= 6, "Invalid temperature")
    row = dict(
        match_scale=scale,
        correct=int(good.sum()),
        groups=int(good.all(dim=(0, 2, 3)).sum()),
        opposite=int((words == other).sum()),
        margin=scalar(margins),
        case_margins=[scalar(x) for x in margins.view(-1, 4, 2).unbind(1)],
        game_entropy=scalar(entropy(p)),
        story_entropy=scalar(entropy(observe(model, story)[1])),
        local_gap=cue_gap(captured[0], mask),
        norm={k: scalar(v.detach().norm()) for k, v in params.items()},
        grad={k: probe_grads(model, v, params) for k, v in probes.items()},
    )
    row.update({k: scalar(v) for k, v in masses(p, mask).items()})
    require(all(v.grad is None for v in model.parameters()), "Probe left gradients")
    return row


def fit_stage(model, rows, arm, measure, midpoint=None):
    require(rows.is_cuda and len(rows) % EVERY == 0, "Unmatched stage")
    opt = optimizer(model.core, arm)
    schedule = WSDSchedule(len(rows), 24, 96)
    params = list(model.core.parameters())
    model.train()
    losses = []
    traces = []
    for step, batch in enumerate(rows):
        set_rates(opt, schedule, step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _, ran = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)
            loss = vocabulary_loss(model, h, batch[:, 1:], 0)
        require(ran == LOOPS, "Depth drift")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if midpoint is not None and step + 1 == len(rows) // 2:
            midpoint()
        if (step + 1) % EVERY == 0:
            opt.zero_grad(set_to_none=True)
            row = measure(step + 1, scalar(torch.stack(losses[-EVERY:])))
            traces.append(row)
            model.train()
    model.eval()
    return traces


def snapshot(model, path):
    state = {k: v.cpu() for k, v in model.core.state_dict().items()}
    with path.open("xb") as f:
        torch.save(state, f)
    before = _fingerprint(model)
    model.core.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    require(before == _fingerprint(model), "Checkpoint drift")
    return before


def train_one(folder, parent, base, seed, arm, tok, data, pin, probe, held, primary, orders):
    name = f"{seed}.{arm}"
    folder.mkdir(parents=True, exist_ok=False)
    paired = pin["paired"][str(seed)]
    model = build(parent, base.core, seed, arm)
    if arm == "temperature":
        baseline = build(parent, base.core, seed, "control")
        require(_fingerprint(baseline) == paired["start"], "Wrong paired start")
        require(
            all(torch.equal(v, model.state_dict()[k]) for k, v in baseline.state_dict().items()),
            "Unmatched initial weights",
        )
    else:
        require(_fingerprint(model) == paired["start"], "Wrong initial weights")
    initial = _fingerprint(model)
    live = Sessions(parent, tok)
    before = live.measure()
    require(before == LIVE, "Memory check failed before training")
    torch.manual_seed(seed)
    model.cuda()
    first = diagnostics(model, **probe)
    require(abs(first["match"] - pin["cross"][str(seed)]["match"]) < 1e-6, "Initial attention drift")
    print(name, "initial", first["match"], flush=True)
    save(folder / "initial.json", first)
    stages = {}
    total = 0
    for stage, rows in data.items():
        require(len(rows) == LENGTHS[stage] and digest(rows) == paired["streams"][stage], "Training stream drift")
        start = perf_counter()
        torch.cuda.reset_peak_memory_stats()

        def measure(step, loss):
            row = dict(step=total + step, loss=loss, **diagnostics(model, **probe))
            print(
                name,
                stage,
                row["step"],
                "loss",
                loss,
                "match",
                row["match"],
                "groups",
                row["groups"],
                "scale",
                round(row["match_scale"], 5),
                flush=True,
            )
            return row

        traces = fit_stage(model, rows.cuda(), arm, measure, live.revise if stage == "balanced" else None)
        total += len(rows)
        fingerprint = snapshot(model, folder / f"{stage}.pt")
        stats = dict(
            traces=traces,
            seconds=round(perf_counter() - start, 3),
            peak_bytes=torch.cuda.max_memory_allocated(),
            fingerprint=fingerprint,
        )
        save(folder / f"{stage}.json", stats)
        stages[stage] = stats
    model.cpu()
    after = live.measure()
    require(live.revised and after == LIVE and _fingerprint(parent) == pin["parent"], "Protected memory drift")
    require(total == sum(LENGTHS.values()) and _fingerprint(model) != initial, "Incomplete fit")
    score, _ = evaluate(model, tok, held, primary, orders, LOOPS)
    require(_fingerprint(model) == stages["balanced"]["fingerprint"], "Evaluation drift")
    result = dict(
        seed=seed,
        parent=parent.seed,
        arm=arm,
        initial=initial,
        paired=paired["start"],
        before=before,
        after=after,
        targets=TARGETS,
        streams=paired["streams"],
        score=score,
        stages=stages,
        step_zero=first,
    )
    save(folder / "result.json", result)
    print(
        "COMPLETE", name, len(score["solved"]), sum(map(len, score["followup"]["solved"])), score["wheels"], flush=True
    )


def run(a):
    tok = load(a.tokenizer)
    pin = read(PIN)
    text, mon = stories(tok, a.cache)
    probe = prepare_probe(tok, text, mon["audit"], pin)
    _, held = evaluation_stories(tok, a.cache, confirmation=True)
    primary, orders = panels(tok, held, read(HISTORY))
    a.out.mkdir(parents=True, exist_ok=True)
    print(torch.__version__, torch.cuda.get_device_name(), "targets per fit", TARGETS, flush=True)
    for lineage, seed, arms in assignments():
        group = pin["parents"][str(lineage)]
        base, _, parent = make(a.root, a.wheels, lineage, "uniform")
        require(group["parent"] == _fingerprint(parent) and group["wheel"] == _fingerprint(base), "Source drift")
        data = curriculum(tok, seed, text)
        require({k: digest(v) for k, v in data.items()} == group["paired"][str(seed)]["streams"], "Wrong curriculum")
        for arm in arms:
            folder = a.out / f"{seed}.{arm}"
            if a.resume and (folder / "result.json").exists():
                done = read(folder / "result.json")
                require(
                    (done["seed"], done["parent"], done["arm"], done["streams"])
                    == (seed, lineage, arm, group["paired"][str(seed)]["streams"]),
                    "Wrong completed fit",
                )
                continue
            train_one(folder, parent, base, seed, arm, tok, data, group, probe, held, primary, orders)
    print("ALL 18 FITS COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "cache", "root", "wheels", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--resume", action="store_true", help="Reuse completed fits only. Preserve interrupted folders separately."
    )
    run(p.parse_args())
