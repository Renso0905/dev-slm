"""Frozen, free neural predictions. Bank probes and target labels stay outside this path."""

from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .balance_probe import PANELS, panels
from .balance_train import args, start, stories, streams
from .context_eval import retention
from .context_play import STEPS
from .context_probe import summarize
from .context_report import pack
from .interaction_probe import complete
from .nextlat_v49 import HOLDOUT, WIDTH, digest
from .pass_report import require
from .pass_train import BATCH, save
from .supplied import load
from .v5_report import read, valid_positive
from .wheel_eval import predict
from .wheel_probe import measure
from .wheels import LOOPS


@torch.inference_mode()
def language(model, rows, *, loops=LOOPS):
    require(not model.training and rows.shape == (HOLDOUT, WIDTH + 1), "Wrong story panel")
    values = []
    hits = 0
    rotated = []
    rotated_hits = 0
    for batch in rows.split(BATCH):
        hidden, _, depth = model.forward_hidden(batch[:, :-1], num_loops=loops)
        require(depth == loops, "Depth drift")
        logits = model.embedder.project_logits(hidden).float()
        y = batch[:, 1:]
        values.append(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").mean())
        # Post-hoc control. Pair each prediction with the same position in a different
        # story. This preserves every prediction and the exact distribution of targets.
        other = y.roll(1, dims=0)
        rotated.append(F.cross_entropy(logits.flatten(0, 1), other.flatten(), reduction="none").mean())
        words = logits.argmax(-1)
        hits += int((words == y).sum())
        rotated_hits += int((words == other).sum())
    return dict(
        nll=round(torch.stack(values).mean().item(), 6),
        correct=hits,
        rotated_nll=round(torch.stack(rotated).mean().item(), 6),
        rotated_correct=rotated_hits,
    )


@torch.inference_mode()
def reasoning(model, tok, prepared, *, sweep=()):
    results = {}
    for name, (rows, ids) in prepared.items():
        record = {}
        primary = any(name in keys for keys in PANELS.values())
        modes = ("4", "uniform", "suffix") if primary or name in sweep else ("4",)
        if name in sweep:
            modes += ("1", "2", "8")
        for mode in modes:
            x = ids[:, -3:] if mode == "suffix" else ids
            _, words, ends = predict(model, x, int(mode) if mode.isdigit() else LOOPS, disable=mode == "uniform")
            score = measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok)
            record[mode] = pack(summarize(score))
            if mode == "4":
                record["solved"] = sorted(complete(score))
                record["exact"] = sorted(complete({"pairs": score["strict"]}))
            if mode == "suffix":
                require(not score["pairs"], "Question shortcut")
        results[name] = record
    return results


def run(a, tok, seed, name, raw, held, prepared):
    model, entries, parent = start(a, seed)
    initial, base = _fingerprint(parent), _fingerprint(model)
    row = dict(entries=entries, fingerprint=base)
    if name != "prior":
        fit = read(a.out / f"{seed}.{name}.json")
        expected = dict(seed=seed, arm=name, parent=initial, start=base, entries=entries, stream=digest(raw[name]))
        require(all(fit[k] == v for k, v in expected.items()), "Mismatched study inputs")
        require(len(fit["loss_by_64"]) * 64 == STEPS, "Incorrect budget")
        valid_positive(fit["seconds"], fit["peak_bytes"], *fit["loss_by_64"])
        model.core.load_state_dict(torch.load(a.out / f"{seed}.{name}.pt", map_location="cpu", weights_only=True))
        require(_fingerprint(model) == fit["fingerprint"] != base, "Wrong checkpoint")
        row.update({k: fit[k] for k in ("fingerprint", "stream", "before", "after", "seconds", "peak_bytes")})
    row["wheels"] = retention(model, tok)
    model.cuda()
    row["language"] = {k: language(model, x.cuda()) for k, x in held.items()}
    row["panels"] = reasoning(model, tok, prepared)
    model.cpu()
    require(_fingerprint(model) == row["fingerprint"] and _fingerprint(parent) == initial, "Weight drift")
    return row


def evaluate(a):
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache)
    prepared = {k: (v, torch.tensor([tok.encode(r.prompt) for r in v], device="cuda")) for k, v in panels(tok).items()}
    previous = read(Path("reports/bi_liquid_formats.json"))["seeds"]
    for seed in a.seeds:
        raw = streams(tok, seed, text)
        old = previous[str(seed)]["arms"]["mixed"]
        for name in ("prior", *a.arms):
            row = run(a, tok, seed, name, raw, held, prepared)
            if name == "prior":
                require(
                    row["wheels"] == old["wheels"] and row["language"]["confirm"]["nll"] == old["nll"],
                    "Changed starting diagnostic",
                )
                for key, p in old["panels"].items():
                    require(all(row["panels"][key][m] == p[m] for m in ("4", "solved")), "Changed prior scores")
            save(
                a.out / f"{seed}.{name}.eval.json",
                dict(seed=seed, arm=name, held={k: digest(v) for k, v in held.items()}, row=row),
            )
            print(
                seed,
                name,
                row["language"],
                sum(row["wheels"].values()),
                [row["panels"][k]["4"][2] for k in PANELS["fresh"]],
                flush=True,
            )


if __name__ == "__main__":
    evaluate(args())
