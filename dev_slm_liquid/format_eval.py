"""Evaluate paired versions of the same exception games. Never train or select on results."""

import json
from statistics import mean

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_eval import retention
from .context_play import STEPS
from .context_probe import GROUPS, summarize
from .context_report import METRICS, eligible, pack
from .format_audit import verify
from .format_probe import CATEGORIES, FORMATS, trials, validate
from .format_train import ARMS, FOLLOWUP, POSITIONS, args, practice, restore
from .interaction_probe import complete
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import evaluate
from .supplied import load
from .v5_report import read, valid_positive
from .v5_train import data
from .wheel_eval import predict
from .wheel_probe import measure
from .wheels import LOOPS

ACTIVE = ("mixed", "separate", "positions")


def categories(arm):
    if arm in FOLLOWUP:
        return dict(CATEGORIES, structure=("AXB", "BAX"))
    return CATEGORIES


DEPTHS = ("1", "2", "4", "8")


@torch.inference_mode()
def score(model, tok, arm, panels):
    modes = (*DEPTHS, "uniform", "suffix") if arm in ACTIVE else ("4",)
    result = {}
    for name, (rows, ids) in panels.items():
        record = {}
        for mode in modes:
            d = int(mode) if mode in DEPTHS else LOOPS
            x = ids[:, -3:] if mode == "suffix" else ids
            _, words, ends = predict(model, x, d, disable=mode == "uniform")
            observed = measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok)
            record[mode] = pack(summarize(observed))
            if mode == "4":
                record["solved"] = sorted(complete(observed))
            if mode == "suffix":
                require(not observed["pairs"], "Query shortcut")
        result[name] = record
    return result


def collect(a, tok, held, seed, panels):
    baseline = read(a.out / f"{seed}.reader.json")
    controls = baseline["results"]
    require(set(controls) == set(FORMATS), "Incomplete reader")
    for row in controls.values():
        require(set(row) == {"zero_prompt", "8"}, "Missing reader mode")
        for counts in row.values():
            require(pack(dict(zip(METRICS, counts, strict=True))) == counts, "Bad reader score")
    raw = practice(tok, seed)
    verify(tok, raw)
    arms = {}
    for arm in ("prior", *ARMS, *FOLLOWUP):
        model, entries, parent = restore(a, seed)
        before = _fingerprint(model)
        initial = _fingerprint(parent)
        require(initial == baseline["parent"], "Mismatched reader")
        row = dict(entries=entries, fingerprint=before)
        if arm != "prior":
            fit = read(a.out / f"{seed}.{arm}.json")
            expected = dict(arm=arm, seed=seed, start=before, parent=initial, entries=entries, stream=digest(raw[arm]))
            require(all(fit[k] == v for k, v in expected.items()), "Wrong stream or initialization")
            require(len(fit["loss_by_64"]) * 64 == STEPS, "Wrong training budget")
            valid_positive(fit["peak_bytes"], fit["seconds"], *fit["loss_by_64"])
            model.core.load_state_dict(torch.load(a.out / f"{seed}.{arm}.pt", map_location="cpu", weights_only=True))
            require(_fingerprint(model) == fit["fingerprint"] != before, "Invalid learned block")
            row.update({k: fit[k] for k in ("fingerprint", "stream", "seconds", "peak_bytes")})
        row["wheels"] = retention(model, tok)
        model.cuda()
        row["nll"] = round(evaluate(model, held.cuda(), LOOPS), 6)
        valid_positive(row["nll"])
        row["panels"] = score(model, tok, arm, panels)
        model.cpu()
        require(
            _fingerprint(model) == row["fingerprint"] and _fingerprint(parent) == initial, "Unexpected weight drift"
        )
        arms[arm] = row
        print(seed, arm, [row["panels"][k]["4"][2] for k in FORMATS], flush=True)
    return dict(parent=initial, reader=controls, arms=arms)


def compare(runs, arm, name):
    def values(a, mode="4", index=2):
        return [r["arms"][a]["panels"][name][mode][index] for r in runs]

    full = values(arm)
    null = "positions_null" if arm in FOLLOWUP else "shuffled"
    controls = {k: values(k) for k in ("prior", "fixed", null)}
    controls["uniform"] = values(arm, "uniform")
    for mode in ("8", "zero_prompt"):
        controls["reader_" + mode] = [r["reader"][name][mode][2] for r in runs]
    result = dict(
        groups=full,
        controls={k: sum(v) for k, v in controls.items()},
        passes=eligible(full, list(controls.values())),
        pairs=sum(values(arm, index=1)),
        strict=sum(values(arm, index=3)),
        by_depth={d: sum(values(arm, d)) for d in DEPTHS},
    )
    if arm == "mixed":
        result["beats_separate"] = eligible(full, [values("separate")])
    if arm == "positions":
        result["beats_mixed"] = eligible(full, [values("mixed")])
    return result


def overlap(row, names):
    solved = set(range(GROUPS))
    for name in ("original", *names):
        panel = row["panels"][name]
        ids = panel["solved"]
        require(
            ids == sorted(set(ids)) and set(ids) <= set(range(GROUPS)) and len(ids) == panel["4"][2], "Bad group ids"
        )
        solved.intersection_update(ids)
    return len(solved)


def combine(runs):
    results = {}
    for arm in ("prior", *ARMS, *FOLLOWUP):
        rows = [r["arms"][arm] for r in runs]
        result = dict(
            wheels=sum(sum(r["wheels"].values()) for r in rows),
            nll=round(mean(r["nll"] for r in rows), 5),
            groups={k: sum(r["panels"][k]["4"][2] for r in rows) for k in FORMATS},
            overlap={c: [overlap(row, names) for row in rows] for c, names in categories(arm).items()},
        )
        if arm in ACTIVE:
            tests = {name: compare(runs, arm, name) for name in FORMATS}
            result.update(
                tests=tests, passes={k: all(tests[n]["passes"] for n in names) for k, names in categories(arm).items()}
            )
        results[arm] = result
    return results


if __name__ == "__main__":
    a = args(evaluate=True)
    tok = load(a.tokenizer)
    prompts = validate(tok)
    held = data(tok, a.cache, "confirm")[1]
    panels = {}
    for name in FORMATS:
        rows = trials(name)
        panels[name] = rows, torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda")
    print(list(FORMATS), flush=True)
    seeds = {s: collect(a, tok, held, s, panels) for s in SEEDS}
    report = dict(
        prompts=prompts,
        positions=POSITIONS,
        metrics=METRICS,
        groups_per_seed=GROUPS,
        held=digest(held),
        formats=FORMATS,
        results=combine(list(seeds.values())),
        seeds=seeds,
    )
    with a.dest.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
