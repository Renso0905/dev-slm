"""Replay full-width BACA endpoints without training feedback or answer choices."""

import json
from statistics import mean, median

import torch

from dev_slm.eval.generalization import _fingerprint

from .balance_eval import language
from .balance_report import joint, validate_vector
from .bundle_v49 import SEEDS
from .context_play import BATCH, WIDTH
from .context_probe import summarize
from .context_report import METRICS, pack
from .interaction_probe import complete
from .nextlat_v49 import HOLDOUT, digest
from .nextlat_v49 import WIDTH as STORY_WIDTH
from .pass_report import require
from .pass_train import save
from .scale6 import INTERVAL, PAST, PREFIX, SIZES, TARGETS, args, build, history, memory_loss, metadata, restore
from .supplied import load
from .v5_report import read, valid_positive
from .v6_probe import NEW, battery_rows
from .v6_train import UPDATES, stories, streams
from .wheel_eval import predict
from .wheel_probe import PANELS, N, measure, panel
from .wheels import LOOPS


@torch.inference_mode()
def score(model, tok, rows):
    ids = torch.tensor([tok.encode(r.prompt) for r in rows], device=next(model.parameters()).device)
    _, words, ends = predict(model, ids, LOOPS)
    return measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok)


def probe(model, tok, rows):
    result = score(model, tok, rows)
    return {
        "4": pack(summarize(result)),
        "solved": sorted(complete(result)),
        "exact": sorted(complete({"pairs": result["strict"]})),
    }


@torch.inference_mode()
def episodic(model, held):
    """Change only the past pages. Keep tokens, events and prediction targets fixed."""
    values = {}
    device = next(model.parameters()).device
    for label, shift in (("matched", 0), ("rotated", 1)):
        losses = []
        for batch in held[:, :WIDTH].split(BATCH):
            past = history(batch[:, :PAST].roll(shift, 0), device)
            losses.append(memory_loss(model, batch.to(device), past, split="development"))
        values[label] = round(torch.stack(losses).mean().item(), 6)
    return values


def endpoint(a, seed, size, stream):
    name = f"{seed}.{size}"
    fit = read(a.out / f"{name}.json")
    model = restore(a.out / f"{name}.pt")
    info = metadata(model, size)
    expected = dict(**info, start=_fingerprint(build(size, seed)), stream=stream, targets=TARGETS)
    require(
        model.seed == seed and all(fit[k] == v for k, v in expected.items()) and fit["start"] != fit["fingerprint"],
        "Mismatched endpoint or training stream",
    )
    valid_positive(fit["seconds"], fit["peak_bytes"], *fit["loss_by_64"])
    require(len(fit["loss_by_64"]) * 64 == UPDATES, "Wrong step count")
    row = {k: fit[k] for k in ("start", "fingerprint", "stream", "targets", "seconds", "peak_bytes")}
    row["loss_by_64"] = [round(x, 6) for x in fit["loss_by_64"]]
    return model, info, row


def evaluate(a, tok, seed, size, raw, held, probes):
    name = f"{seed}.{size}"
    model, info, row = endpoint(a, seed, size, digest(raw))
    model.cuda()
    fresh = held["fresh"]
    row["language"] = {k: language(model, x.cuda()) for k, x in held.items()}
    _, first, second = predict(model, fresh[:, :32].cuda(), LOOPS)
    row["two_tokens"] = int((torch.stack([first, second], 1).cpu() == fresh[:, 32:34]).all(1).sum())
    row["memory"] = episodic(model, fresh)
    row["panels"] = {k: probe(model, tok, rows) for k, rows in probes.items() if k in NEW}
    row["wheels"] = {k: len(score(model, tok, panel(k, "audit"))["strict"]) for k in PANELS}
    model.cpu()
    require(metadata(model, size) == info, "Evaluation changed weights")
    print(name, row["language"]["fresh"], row["memory"], len(joint(row, NEW)), flush=True)
    save(a.out / f"{name}.eval.json", dict(held={k: digest(x) for k, x in held.items()}, row=row))


def validate(row):
    require(row["targets"] == TARGETS and len(row["loss_by_64"]) == UPDATES // 64, "Budget drift")
    valid_positive(row["seconds"], row["peak_bytes"], *row["loss_by_64"], *row["memory"].values())
    require(
        row["start"] != row["fingerprint"]
        and set(row["panels"]) == set(NEW)
        and set(row["wheels"]) == set(PANELS)
        and set(row["memory"]) == {"matched", "rotated"},
        "Invalid endpoint",
    )
    require(
        0 <= row["two_tokens"] <= HOLDOUT and set(row["language"]) == {"confirm", "audit", "fresh"}, "Incomplete panel"
    )
    for v in row["language"].values():
        valid_positive(v["nll"], v["rotated_nll"])
        require(all(0 <= v[k] <= HOLDOUT * STORY_WIDTH for k in ("correct", "rotated_correct")), "Invalid hits")
    for p in row["panels"].values():
        validate_vector(p["4"])
    for k in ("solved", "exact"):
        joint(row, NEW, k)
    require(all(type(v) is int and 0 <= v <= N for v in row["wheels"].values()), "Invalid strict pair count")


def aggregate(seeds):
    require(set(map(int, seeds)) == set(SEEDS) and len(seeds) == len(SEEDS), "Incomplete seeds")
    for pair in seeds.values():
        require(set(pair) == set(SIZES) and len({row["stream"] for row in pair.values()}) == 1, "Unmatched data")
        for row in pair.values():
            validate(row)
    results = {}
    for size in SIZES:
        rows = [pair[size] for pair in seeds.values()]
        results[size] = dict(
            nll=round(mean(r["language"]["fresh"]["nll"] for r in rows), 6),
            correct=sum(r["language"]["fresh"]["correct"] for r in rows),
            two_tokens=sum(r["two_tokens"] for r in rows),
            memory={k: round(mean(r["memory"][k] for r in rows), 6) for k in ("matched", "rotated")},
            wheels=sum(sum(r["wheels"].values()) for r in rows),
            groups=[len(joint(r, NEW)) for r in rows],
            exact=[len(joint(r, NEW, "exact")) for r in rows],
            seconds=median(r["seconds"] for r in rows),
            peak_bytes=max(r["peak_bytes"] for r in rows),
        )
    return results


def report(a, tok, text, held):
    hashes = {k: digest(x) for k, x in held.items()}
    seeds = {}
    architecture = {}
    for seed in SEEDS:
        stream = digest(streams(tok, seed, text)["mixed"])
        pair = {}
        for size in SIZES:
            name = f"{seed}.{size}"
            data = read(a.out / f"{name}.eval.json")
            row = data["row"]
            require(data["held"] == hashes and row["stream"] == stream, "Stream drift")
            _, meta, expected = endpoint(a, seed, size, stream)
            require(all(row[k] == v for k, v in expected.items()), "Replay drift")
            architecture[size] = {k: meta[k] for k in ("counts", "components", "config")}
            pair[size] = row
        seeds[seed] = pair
    return dict(
        architecture=architecture,
        seeds=seeds,
        held=hashes,
        steps=UPDATES,
        loops=LOOPS,
        memory_interval=INTERVAL,
        targets=TARGETS,
        story_targets=HOLDOUT * STORY_WIDTH,
        memory_targets=HOLDOUT * (WIDTH - PAST - PREFIX),
        wheel_pairs=len(PANELS) * N,
        metrics=METRICS,
        results=aggregate(seeds),
    )


if __name__ == "__main__":
    a = args(evaluate=True)
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache)
    if a.dest:
        result = report(a, tok, text, held)
        with a.dest.open("x") as f:
            json.dump(result, f, allow_nan=False, separators=(",", ":"))
        print(result["results"])
    else:
        probes = battery_rows(tok)
        for seed in a.seeds:
            raw = streams(tok, seed, text)["mixed"]
            for size in a.sizes:
                evaluate(a, tok, seed, size, raw, held, probes)
