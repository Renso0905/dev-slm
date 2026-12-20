"""Matched v4.1.2 evaluation. Test answers are read only after free decoding."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint

from .readout_compare import competing_pair
from .readout_trace import prepare
from .study_v412 import ARMS, MAIN, SEEDS, SIMPLE, restore
from .supplied import COLORS, ITEMS, load, target
from .supplied_eval import NEW_ITEMS, generate
from .verify_actions import evaluate as device_eval
from .verify_paths import direct_pairs, emissions, forward, replay, summarize, trace_metrics, worlds


def heldout(n):
    # A further disjoint index block with a different composed question.
    data = worlds(n)
    for key in ("fresh", "fresh_edit", "fresh_saw"):
        del data[key]
    a, b = map(list, zip(*(competing_pair(i) for i in range(4000, 4000 + n)), strict=True))
    for kind, rows in (("transfer", a), ("transfer_edit", b)):
        data[kind] = [replace(r, prompt=f"Which color is on the item the {r.prompt.split()[-3]} has?") for r in rows]
    for name, rows in zip(
        ("has", "saw", "has_edit", "saw_edit"),
        zip(*(direct_pairs(i) for i in range(360, 360 + n)), strict=True),
        strict=True,
    ):
        data[name] = list(rows)
    return data


def predict(model, tok, batch, *, reference=False):
    if model.training or any(e.scope.split != "development" for e in batch):
        raise ValueError("Frozen development models and examples only")
    # The legacy trace reconstructs the final path only. A trajectory model
    # must instead use its native selector for both the answer and newline.
    if hasattr(model.cell.binding, "selector"):
        return torch.tensor([v if v is not None else -1 for v in generate(model, tok, batch)])
    device = model.cell.P.weight.device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        ids, rows, allow, mem = prepare(model, tok, batch)
        stop = tok.token_to_id("\n")
        if ((mem.sources.ids == stop) & mem.sources.valid).any():
            raise ValueError("Unexpected stop in evidence")
        start = forward(model, ids, mem, rows=rows, attention_allow_mask=allow, use_cache=True)
        word, long, _ = emissions(model, mem, start, "learned", None, None, True)
        tail = forward(model, word[:, None], mem, past_cache=start[-1])
        last, _, _ = emissions(model, mem, tail, "learned", None, None, False)
        pred = word.masked_fill(long | (word == stop) | (last != stop), -1).cpu()
    if reference:
        ordinary = generate(model, tok, batch)
        if pred.tolist() != [v if v is not None else -1 for v in ordinary]:
            raise ValueError("Batched result differs from free generation")
    return pred


def facts_eval(model, tok, n=120):
    measured = {}
    scores = {}
    for kind, rows in heldout(n).items():
        pred = torch.cat(
            [predict(model, tok, rows[j : j + 40], reference=(kind == "has" and not j)) for j in range(0, n, 40)]
        )
        expected = torch.tensor([target(tok, r.answer)[0] for r in rows])
        choices = COLORS
        if kind.startswith(("has", "saw", "owner")):
            choices = ITEMS
        elif kind == "new_owner_lookup":
            choices = NEW_ITEMS
        valid = torch.isin(pred, torch.tensor([target(tok, w)[0] for w in choices]))
        hit = pred == expected
        measured[kind] = pred, hit, valid
        scores[kind] = [int(hit.sum()), int(valid.sum())]
    edits = {
        "owner": "owner_edit",
        "item": "item_edit",
        "composition": "binding",
        "irrelevant": "irrelevant",
        "reorder": "reorder",
        "paraphrase": "paraphrase",
        "competition": "competition_edit",
        "query": "competition_saw",
        "transfer": "transfer_edit",
        "direct_query": "saw",
        "direct_edited": "saw_edit",
        "has": "has_edit",
        "saw": "saw_edit",
    }
    before = {"direct_query": "has", "direct_edited": "has_edit", "query": "competition"}
    pairs = {}
    for task, change in edits.items():
        first = before.get(task, task if task in ("owner", "item", "competition", "transfer", "has", "saw") else "base")
        pairs[task] = summarize(measured[first], measured[change])
    all_four = torch.stack([measured[k][1] for k in ("has", "saw", "has_edit", "saw_edit")]).all(0)
    return dict(worlds=n, all_four=int(all_four.sum()), pairs=pairs, correct_and_valid=scores)


def matched(rows):
    if not rows:
        raise ValueError("No arms")
    first = rows[0]
    for r in rows:
        for k in ("size", "steps", "loops", "counts", "tokenizer"):
            if r[k] != first[k]:
                raise ValueError(f"Unmatched {k}")
    for simple in (True, False):
        if len({r["stream"] for r in rows if (r["arm"] in SIMPLE) == simple}) > 1:
            raise ValueError("Different streams within one curriculum")


@torch.inference_mode()
def score(path, tok, device):
    model, s = restore(path, device)
    if s["arm"] != path.stem or s["seed"] != int(path.parent.name):
        raise ValueError("Incorrect experiment identity")
    facts = facts_eval(model, tok)
    buttons = device_eval(model, tok)
    familiar = device_eval(model, tok, device_split="train")
    if _fingerprint(model) != s["fingerprint"]:
        raise RuntimeError("Weights changed")
    result = dict(stats=s, facts=facts, buttons=buttons, familiar=familiar)
    with path.with_suffix(".json").open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(
        s["seed"],
        s["arm"],
        "device",
        buttons["decisions"]["both_conflicting"],
        "four",
        facts["all_four"],
        "composed",
        facts["pairs"]["composition"]["both"],
        flush=True,
    )


@torch.inference_mode()
def retention(path, tok):
    """Use the previous CPU FP32 probes and the exact same two-action openings."""
    from .probe_buttons_v41 import buttons

    model, stats = restore(path)
    result = buttons(model, tok)
    if _fingerprint(model) != stats["fingerprint"]:
        raise RuntimeError("Weights changed")
    with path.with_suffix(".retention").open("x", encoding="utf8") as f:
        json.dump(dict(fingerprint=stats["fingerprint"], measures=result), f, allow_nan=False)
    print(stats["seed"], stats["arm"], "retained", result["retention"]["both"], flush=True)


@torch.inference_mode()
def trace(model, tok, n=120):
    """Post-hoc frozen readout diagnosis on competing color questions."""
    data = heldout(n)
    metrics, hits, prefers = {}, {}, {}
    for name in ("competition", "competition_edit", "competition_saw"):
        rows = data[name]
        batches = []
        decoded = []
        for offset in range(0, n, 40):
            batch = rows[offset : offset + 40]
            pred, mass, paths, gate, ids = replay(model, tok, batch, offset)
            batches.append(trace_metrics(tok, name, batch, offset, paths, gate, ids, mass))
            decoded.append(pred)
        values = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
        prefers[name] = values["prefers_requested"].bool()
        metrics[name] = {k: float(v.mean()) for k, v in values.items()}
        gold = torch.tensor([target(tok, r.answer)[0] for r in rows])
        hits[name] = {}
        for mode in decoded[0]:
            words = torch.cat([b[mode] for b in decoded])
            hits[name][mode] = words == gold
            for key, vocab in (("items", ITEMS), ("colors", COLORS)):
                valid = torch.tensor([target(tok, w)[0] for w in vocab])
                metrics[name][mode + "_" + key] = int(torch.isin(words, valid).sum())
    pairs = {}
    for change in ("competition_edit", "competition_saw"):
        pairs[change] = {k: int((v & hits[change][k]).sum()) for k, v in hits["competition"].items()}
        pairs[change]["path_prefers_both"] = int((prefers["competition"] & prefers[change]).sum())
    return dict(worlds=n, metrics=metrics, pairs=pairs)


def combine(root, output):
    result = {}
    runs = []
    for seed in SEEDS:
        for name in ARMS if seed == SEEDS[0] else MAIN:
            report = json.loads((root / str(seed) / (name + ".json")).read_text())
            s = report["stats"]
            if s["seed"] != seed or s["arm"] != name or s["steps"] != 400:
                raise ValueError("Unexpected run")
            runs.append(s)
            b = report["buttons"]
            f = report["facts"]
            result[f"{seed}_{name}"] = dict(
                weights=s["parameters"],
                fingerprint=s["fingerprint"],
                final_nll=s["final_nll"],
                decisions=b["decisions"],
                familiar=report["familiar"]["decisions"],
                geometry={k: v["abs_cos"] for k, v in b["geometry"].items()},
                first_write=b["dynamics"][0],
                immediate=b["cues"]["real"]["goal"],
                all_four=f["all_four"],
                pairs={k: [v["both"], v["changed"], v["valid_flips"]] for k, v in f["pairs"].items()},
                singles=f["correct_and_valid"],
            )
            if name in MAIN:
                if name in ("matched", "v412"):
                    extra = json.loads((root / str(seed) / (name + ".trace")).read_text())
                    if extra["fingerprint"] != s["fingerprint"]:
                        raise ValueError("Trace run has different weights")
                    for change, key in (("competition_edit", "competition"), ("competition_saw", "query")):
                        if extra["trace"]["pairs"][change]["learned"] != f["pairs"][key]["both"]:
                            raise ValueError("Trace disagrees with free answers")
                    result[f"{seed}_{name}"]["trace"] = extra["trace"]
                check = json.loads((root / str(seed) / (name + ".retention")).read_text())
                if check["fingerprint"] != s["fingerprint"]:
                    raise ValueError("Retention run has different weights")
                v = check["measures"]
                result[f"{seed}_{name}"]["retention"] = {
                    k: v[k]
                    for k in (
                        "immediate",
                        "retention",
                        "split_delay",
                        "return_a",
                        "forced_a",
                        "routed_a",
                        "saved_a",
                        "both_relations",
                    )
                }
    matched(runs)
    report = dict(
        protocol="baca-v412-joint-1",
        steps=400,
        size=runs[0]["size"],
        loops=runs[0]["loops"],
        tokenizer=runs[0]["tokenizer"],
        counts=runs[0]["counts"],
        counts_order=["prompt", "evidence", "targets"],
        streams={s["arm"]: s["stream"] for s in runs if s["arm"] in ("simple", "matched")},
        pairs_order=["both_correct", "changed", "valid_flips"],
        singles_order=["correct", "valid_item_or_color"],
        runs=result,
    )
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--combine", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--retention", action="store_true")
    group.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if args.combine:
        combine(args.root, args.combine)
    else:
        tok = load(args.tokenizer)
        for path in sorted(args.root.glob("*/*.pt")):
            if args.trace:
                if path.stem in ("matched", "v412") and not path.with_suffix(".trace").exists():
                    model, stats = restore(path, args.device)
                    result = trace(model, tok)
                    if _fingerprint(model) != stats["fingerprint"]:
                        raise RuntimeError("Weights changed")
                    with path.with_suffix(".trace").open("x", encoding="utf8") as output:
                        json.dump(dict(fingerprint=stats["fingerprint"], trace=result), output, allow_nan=False)
                    print(stats["seed"], stats["arm"], result["pairs"], flush=True)
            elif args.retention:
                if path.stem in MAIN and not path.with_suffix(".retention").exists():
                    retention(path, tok)
            elif not path.with_suffix(".json").exists():
                score(path, tok, args.device)
