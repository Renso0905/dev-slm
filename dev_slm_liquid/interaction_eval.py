"""Replay pinned fits and compare each held-out family with its matched controls."""

import json
from statistics import mean

import torch

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS
from .context_eval import retention
from .context_play import FIRST, MOVES, SECOND, STEPS
from .context_probe import FAMILIES, GROUPS
from .context_probe import summarize as summarize_panel
from .context_report import METRICS, eligible, pack
from .context_trace import intervention, sites
from .interaction_probe import ORDERS, aggregate, panel, validate
from .interaction_train import ARMS, POSITIONS, args, start, streams, verify_streams
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import evaluate
from .supplied import load
from .v5_report import read, valid_positive
from .v5_train import data
from .wheel_eval import predict
from .wheel_probe import measure
from .wheels import LOOPS, symbols

UNSEEN = {"exception": "agreement", "agreement": "exception"}
DEPTHS = ("1", "2", "4", "8")


def trace(model, ids, words, pairs):
    """Swap earlier scalar writes only. For a correct pair, the flipped outputs are the opposite truth."""
    correct = torch.zeros(len(ids) // 2, dtype=torch.bool, device=ids.device)
    correct[pairs] = True
    original = words.view(-1, 2)
    result = {}
    for name, match in (("both", True), ("neither", False)):
        changed = intervention(model, ids, sites(ids, match))
        result[name] = int((correct & (changed == original.flip(1)).all(-1)).sum())
    return result


def reorder(ids, which):
    """Exploratory intervention on the random panel. Hold demonstration order fixed."""
    if which not in ("records", "query", "both") or ids.ndim != 2 or ids.shape[1] != 63:
        raise ValueError("Expected a cue swap on a 63-token prompt")
    changed = ids.clone()
    if which in ("records", "both"):
        changed[:, 1:60:5] = ids[:, 2:60:5]
        changed[:, 2:60:5] = ids[:, 1:60:5]
    if which in ("query", "both"):
        changed[:, -2:] = ids[:, -2:].flip(1)
    return changed


@torch.inference_mode()
def assess(model, tok, arm, order):
    modes = (*DEPTHS, "uniform", "suffix") if arm in UNSEEN else ("4",)
    scores = {m: {} for m in modes}
    swaps = {}
    formats = {}
    for family in FAMILIES:
        rows = panel(family, order)
        ids = torch.tensor([tok.encode(r.prompt) for r in rows], device="cuda")
        for mode in modes:
            loops = int(mode) if mode in DEPTHS else LOOPS
            tokens = ids[:, -3:] if mode == "suffix" else ids
            _, words, ends = predict(model, tokens, loops, disable=mode == "uniform")
            score = measure(rows, words.tolist(), (ends == tok.token_to_id("\n")).tolist(), tok)
            scores[mode][family] = score
            if mode == "suffix":
                require(not score["pairs"], "Query-only shortcut")
            if mode == "4" and family == UNSEEN.get(arm):
                swaps = trace(model, ids, words, score["pairs"])
                if order == "random":
                    for location in ("records", "query", "both"):
                        _, w, e = predict(model, reorder(ids, location), LOOPS)
                        outcome = measure(rows, w.tolist(), (e == tok.token_to_id("\n")).tolist(), tok)
                        formats[location] = pack(summarize_panel(outcome))
    result = {m: aggregate(s) for m, s in scores.items()}
    if formats:
        result["cue_swaps"] = formats
    if swaps:
        result["reversed_pairs"] = swaps
    return result


def audit_rules(tok, streams):
    """Independently decode all coherent plays, including the shared single-cue batches."""
    rings, _, _ = symbols(tok)
    mapping = torch.full((int(rings.max()) + 1,), -1)
    mapping[rings.flatten()] = torch.arange(rings.numel())
    for arm, batch in streams.items():
        if arm == "shuffled":
            continue
        for offset in (0, 1) if arm == "single" else (1,):
            x, a, b, y, _ = batch[offset::3].reshape(-1, MOVES, 5).unbind(-1)
            x, y = mapping[x], mapping[y]
            require(bool(((x >= 0) & (x != y) & (x // 3 == y // 3)).all()), "Invalid wheel move")
            steps = (y - x) % 3
            columns = []
            for left in FIRST:
                for right in SECOND:
                    chosen = (a == tok.encode(" " + left)[0]) & (b == tok.encode(" " + right)[0])
                    require(bool((chosen.sum(1) == 3).all()), "Unbalanced cue combinations")
                    values = steps[chosen].view(-1, 3)
                    require(bool((values == values[:, :1]).all()), "Conflicting coherent moves")
                    columns.append(values[:, 0])
            u, v, w, z = columns
            valid = {
                "single": (u != z) & (v != w),
                "agreement": (u == z) & (v == w) & (u != v),
                "exception": (u == z) ^ (v == w),
            }
            require(bool(valid[arm].all()), "Unexpected rule family")


def collect(a, tok, held, seed):
    controls = read(a.out / f"{seed}.reader.json")
    for order in ORDERS:
        for mode in ("zero_prompt", "8"):
            values = controls["results"][order][mode]
            for f in FAMILIES:
                v = values["panels"][f]
                require(len(v) == len(METRICS) and pack(dict(zip(METRICS, v, strict=True))) == v, "Bad reader panel")
            require(0 <= values["edits"] <= min(values["panels"][f][2] for f in UNSEEN), "Invalid edit count")
    raw = streams(tok, seed)
    verify_streams(raw)
    audit_rules(tok, raw)
    arms = {}
    for arm in ("prior", *ARMS):
        model, entries, parent = start(a.root, a.wheels, a.previous, seed)
        initial = _fingerprint(parent)
        require(initial == controls["parent"], "Reader mismatch")
        start_fp = _fingerprint(model)
        info = dict(entries=entries, fingerprint=start_fp)
        if arm != "prior":
            fit = read(a.out / f"{seed}.{arm}.json")
            expected = dict(
                seed=seed, arm=arm, entries=entries, parent=initial, start=start_fp, stream=digest(raw[arm])
            )
            require(all(fit[k] == v for k, v in expected.items()), "Mismatched fit or observations")
            require(len(fit["loss_by_64"]) * 64 == STEPS, "Wrong step count")
            valid_positive(fit["seconds"], fit["peak_bytes"], *fit["loss_by_64"])
            model.core.load_state_dict(torch.load(a.out / f"{seed}.{arm}.pt", weights_only=True, map_location="cpu"))
            require(_fingerprint(model) == fit["fingerprint"] != start_fp, "Invalid trained weights")
            info.update({k: fit[k] for k in ("fingerprint", "stream", "seconds", "peak_bytes")})
        info["wheels"] = retention(model, tok)
        model.cuda()
        info["nll"] = round(evaluate(model, held.cuda(), LOOPS), 6)
        valid_positive(info["nll"])
        info["scores"] = {order: assess(model, tok, arm, order) for order in ORDERS}
        model.cpu()
        require(_fingerprint(model) == info["fingerprint"] and _fingerprint(parent) == initial, "Weight drift")
        arms[arm] = info
        print(seed, arm, [[v[2] for v in s["4"]["panels"].values()] for s in info["scores"].values()], flush=True)
    return dict(parent=initial, reader=controls["results"], arms=arms)


def compare(runs, arm, order):
    family = UNSEEN[arm]

    def metric(name, mode="4", index=2):
        return [r["arms"][name]["scores"][order][mode]["panels"][family][index] for r in runs]

    groups = metric(arm)
    controls = {k: metric(k) for k in ("prior", "single", "shuffled")}
    controls["uniform"] = metric(arm, "uniform")
    for mode in ("zero_prompt", "8"):
        controls["reader_" + mode] = [r["reader"][order][mode]["panels"][family][2] for r in runs]
    scores = [r["arms"][arm]["scores"][order] for r in runs]
    return dict(
        held_out=family,
        groups=groups,
        controls=controls,
        passes=eligible(groups, list(controls.values())),
        strict=sum(metric(arm, index=3)),
        pairs=sum(metric(arm, index=1)),
        edits=sum(s["4"]["edits"] for s in scores),
        by_depth={d: sum(metric(arm, d)) for d in DEPTHS},
        reversed_pairs={k: sum(s["reversed_pairs"][k] for s in scores) for k in ("both", "neither")},
    )


def summarize(runs):
    results = {}
    for arm in ("prior", *ARMS):
        rows = [r["arms"][arm] for r in runs]
        result = dict(
            wheels=sum(sum(r["wheels"].values()) for r in rows),
            nll=round(mean(r["nll"] for r in rows), 5),
            groups={
                order: {f: sum(r["scores"][order]["4"]["panels"][f][2] for r in rows) for f in FAMILIES}
                for order in ORDERS
            },
        )
        if arm in UNSEEN:
            transfer = {k: compare(runs, arm, k) for k in ORDERS}
            result.update(transfer=transfer, passes=all(transfer[k]["passes"] for k in ("random", "blocked")))
        results[arm] = result
    return results


if __name__ == "__main__":
    a = args(evaluation=True)
    require(tuple(a.seeds) == SEEDS and tuple(a.arms) == ARMS, "Full comparison required")
    tok = load(a.tokenizer)
    prompts = validate(tok)
    held = data(tok, a.cache, "confirm")[1]
    seeds = {s: collect(a, tok, held, s) for s in SEEDS}
    report = dict(
        prompts=prompts,
        positions=POSITIONS,
        groups_per_seed=GROUPS,
        metrics=METRICS,
        held=digest(held),
        results=summarize(list(seeds.values())),
        seeds=seeds,
    )
    with a.dest.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
