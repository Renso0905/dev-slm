"""Matched free decoding. No memory, reader, answer options or gold prefixes on the neural path."""

from collections import defaultdict
from dataclasses import replace

import torch

from .balance_eval import language, reasoning
from .context_eval import retention
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .reasoning_panels import KINDS, evidence, phrase
from .supplied import load, target
from .v5_report import read
from .v6 import BACA6, WIDTHS
from .v6_probe import NEW, battery_rows
from .v6_train import POSITIONS, args, start, stories, streams
from .wheel_eval import predict
from .wheels import LOOPS

IDS = range(111500, 111548)


@torch.inference_mode()
def free_text(system, tok, examples, limit):
    """Group by visible length so the decoder never needs pads or target lengths."""
    by_length = defaultdict(list)
    for i, row in enumerate(examples):
        prefix = tok.encode("\n".join((*row.records, row.prompt)))
        by_length[len(prefix)].append((i, prefix))
    result = [None] * len(examples)
    for items in by_length.values():
        ids = torch.tensor([p for _, p in items], device=next(system.neural.parameters()).device)
        decoded = system.generate(ids, limit)
        for (i, _), out in zip(items, decoded.tolist(), strict=True):
            result[i] = out
    return result


def diagnostics(system, tok):
    # Reuse the v5.7 and v5.9 worlds, with all six records serialized as plain text.
    answer = {}
    for kind in KINDS:
        rows = [evidence(i, kind) for i in IDS]
        decoded = free_text(system, tok, rows, 2)
        answer[kind] = dict(
            correct=sum(out == target(tok, r.answer) for r, out in zip(rows, decoded, strict=True)),
            abstain=decoded.count(target(tok, "?")),
        )
    phrases = []
    for i in IDS:
        for edit in ("base", "binding"):
            row = phrase(i, edit)
            prompt = f"The color and item for the {row.prompt.split()[1]} are"
            phrases.append(replace(row, prompt=prompt))
    decoded = free_text(system, tok, phrases, 3)
    gold = [tok.encode(" " + r.answer + "\n") for r in phrases]
    require(
        all(len(y) == 3 and all(r.answer not in f for f in r.records) for y, r in zip(gold, phrases, strict=True)),
        "Expected unseen two-word answer",
    )
    exact = [x == y for x, y in zip(decoded, gold, strict=True)]
    return dict(
        evidence=answer,
        phrase=dict(
            exact=sum(exact),
            pairs=sum(a and b for a, b in zip(exact[::2], exact[1::2], strict=True)),
            both_words=sum(x[:2] == y[:2] for x, y in zip(decoded, gold, strict=True)),
        ),
    )


def run(a, tok, seed, tier, arm, raw, held, prepared):
    initial = start(a, seed, tier, raw[0, :, :-1])
    if arm == "prior":
        name = f"{seed}.prior"
        system = initial
        meta = initial.metadata()
    else:
        name = f"{seed}.{tier}.{arm}"
        system = BACA6.load(a.out / f"{name}.pt")
        meta = system.metadata()
        fit = read(a.out / f"{name}.json")
        origin = initial.metadata()
        expected = dict(**meta, arm=arm, start=origin["fingerprint"], stream=digest(raw), positions=POSITIONS)
        require(
            (meta["seed"], meta["tier"], meta["parent"]) == (seed, tier, origin["parent"])
            and all(fit[k] == v for k, v in expected.items()),
            "Mismatched fit",
        )
    save(a.out / f"{name}.eval.json", measure(name, system, tok, held, prepared))


def measure(name, system, tok, held, prepared):
    meta = system.metadata()
    model = system.neural
    wheels = retention(model, tok)
    model.cuda()
    language_scores = {k: language(model, x.cuda()) for k, x in held.items()}
    _, one, two = predict(model, held["fresh"][:, :32].cuda(), LOOPS)
    two_hits = int((torch.stack([one, two], 1).cpu() == held["fresh"][:, 32:34]).all(1).sum())
    panels = reasoning(model, tok, prepared, sweep=NEW)
    extra = diagnostics(system, tok)
    model.cpu()
    require(system.metadata() == meta, "Evaluation changed weights")
    print(name, language_scores["fresh"], sum(wheels.values()), [panels[k]["4"][2] for k in NEW], flush=True)
    return dict(
        fingerprint=meta["fingerprint"],
        held={k: digest(x) for k, x in held.items()},
        wheels=wheels,
        language=language_scores,
        panels=panels,
        two_tokens=two_hits,
        **extra,
    )


if __name__ == "__main__":
    a = args(evaluation=True)
    tok = load(a.tokenizer)
    text, held = stories(tok, a.cache)
    prepared = {
        k: (rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda"))
        for k, rows in battery_rows(tok).items()
    }
    for seed in a.seeds:
        raw = streams(tok, seed, text)
        if a.prior:
            run(a, tok, seed, "3M", "prior", raw["mixed"], held, prepared)
            continue
        for arm in a.arms:
            for tier in WIDTHS:
                run(a, tok, seed, tier, arm, raw[arm], held, prepared)
