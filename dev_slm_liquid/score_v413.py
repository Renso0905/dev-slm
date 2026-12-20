"""Frozen, matched evidence and action probes for Bi-Liquid BACA v4.1.3 (#60)."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from dev_slm.eval.generalization import _fingerprint

from .buttons_v41 import question
from .probe_v412 import evaluate as probe
from .readout_compare import competing_pair
from .score_v412 import facts_eval, predict
from .study_v412 import FACTOR_ARMS, SEEDS, buttons, facts, probe_rows, restore
from .supplied import PEOPLE, load, target
from .verify_actions import evaluate
from .verify_paths import direct_pairs

ARMS = ("v412", "mixed16", *FACTOR_ARMS)
NAMES = dict(zip(PEOPLE, ("father", "mother", "king", "child", "friend", "student"), strict=True))
SYNONYMS = {"has": "owns", "saw": "noticed"}
PROPER = dict(zip(PEOPLE, ("Tom", "Alice", "John", "Mary", "Peter", "Sam"), strict=True))
UNRELATED = {"has": "walks", "saw": "ran"}
FORMS = ("original", "renamed", "reworded", "synonym", "renamed_synonym")
START = 9200
N = 120


def variant(row, form):
    """Change only the query verb for synonyms. Renamings cover every occurrence on both sides."""
    if row.scope.split != "development" or form not in FORMS:
        raise ValueError("Expected a development question and known form")
    prompt, records = row.prompt, row.records
    if form.startswith("renamed"):

        def rename(text):
            return " ".join(NAMES.get(w, w) for w in text.split())

        prompt = rename(prompt)
        records = tuple(map(rename, records))
    if form.endswith("synonym"):
        prompt = " ".join(SYNONYMS.get(w, w) for w in prompt.split())
    if form == "reworded":
        _, who, verb, _ = prompt.split()
        prompt = f"The item the {who} {verb} is"
    return replace(row, prompt=prompt, records=records)


def score_columns(model, tok, columns):
    hits = []
    for rows in columns:
        # One verb per column so multi-piece synonyms never change the padding of their twin.
        pred = torch.cat([predict(model, tok, rows[i : i + 40]) for i in range(0, len(rows), 40)])
        hits.append(pred == torch.tensor([target(tok, r.answer)[0] for r in rows]))
    hit = torch.stack(hits)
    return dict(single=int(hit.sum()), strict=int(hit.all(0).sum()), columns=hit.sum(1).tolist())


def generalization(model, tok, n=N):
    out = {}
    for task, generator in (("direct", direct_pairs), ("composition", competing_pair)):
        columns = list(zip(*(generator(i) for i in range(START, START + n)), strict=True))
        out[task] = {}
        for form in FORMS:
            if form == "reworded" and task == "composition":
                continue
            rows = [[variant(r, form) for r in col] for col in columns]
            out[task][form] = score_columns(model, tok, rows)
    return out


def check(stats, arm, seed, archive):
    parent = FACTOR_ARMS.get(arm, arm)
    if (
        (stats["arm"], stats["seed"]) != (arm, seed)
        or stats["parameters"] != (2004481 if arm in FACTOR_ARMS else 1999359)
        or stats["stream"] != archive["streams"][parent]
        or any(stats[k] != archive[k] for k in ("steps", "size", "counts", "loops", "tokenizer"))
    ):
        raise ValueError("Mismatched identity, budget or stream")
    if arm == parent and stats["fingerprint"] != archive["runs"][f"{seed}_{arm}"]["fingerprint"]:
        raise ValueError("Baseline fingerprint changed")


@torch.inference_mode()
def screen(path, tok, arm, seed, archive, device):
    model, stats = restore(path, device)
    check(stats, arm, seed, archive)
    facts = facts_eval(model, tok)
    general = generalization(model, tok)
    devices = {}
    for split in ("train", "development", "extra"):
        d = evaluate(model, tok, device_split=split)["decisions"]
        devices[split] = {k: d[k] for k in ("both_conflicting", "both_matching", "same_response")}
    if _fingerprint(model) != stats["fingerprint"]:
        raise RuntimeError("Evaluation modified weights")
    return dict(
        stats=stats,
        devices=devices,
        strict=facts["all_four"],
        pairs={k: v["both"] for k, v in facts["pairs"].items()},
        generalization=general,
    )


@torch.inference_mode()
def controls(path, tok, arm, seed, archive):
    """Replay each branch intervention in FP32 including a fresh intact comparison."""
    model, stats = restore(path)
    check(stats, arm, seed, archive)
    columns = list(zip(*(direct_pairs(i) for i in range(START, START + N)), strict=True))
    router = model.cell.binding.factors
    results = {}
    for mode in (None, "off", "fixed", "identity", "metric"):
        with patch.object(router, "forward", partial(router.forward, control=mode)):
            results[mode or "intact"] = score_columns(model, tok, columns)
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Control modified weights")
    return dict(stats=stats, controls=results)


def proper_name(row):
    """Replace the complete noun phrase, consistently in the query and all supplied facts."""
    if row.scope.split != "development":
        raise ValueError("Development only")

    def rename(text):
        for who, name in PROPER.items():
            text = text.replace(f"The {who} ", name + " ").replace(f"the {who} ", name + " ")
        return text

    return replace(row, prompt=rename(row.prompt), records=tuple(map(rename, row.records)))


@torch.inference_mode()
def transfer(path, tok, arm, seed, archive):
    """Additional FP32 controls. Unrelated verbs are arbitrary substitutions, not facts."""
    model, stats = restore(path)
    check(stats, arm, seed, archive)
    for verb, word in UNRELATED.items():
        if len(tok.encode(" " + word)) != len(tok.encode(" " + SYNONYMS[verb])):
            raise ValueError("Unmatched query lengths")
    direct = list(zip(*(direct_pairs(i) for i in range(START, START + N)), strict=True))
    composed = list(zip(*(competing_pair(i) for i in range(START, START + N)), strict=True))

    def unrelated(row):
        prompt = " ".join(UNRELATED.get(w, w) for w in row.prompt.split())
        return replace(row, prompt=prompt)

    def replay(columns, transform):
        return score_columns(model, tok, [[transform(row) for row in col] for col in columns])

    result = dict(
        proper=replay(direct, proper_name),
        proper_composed=replay(composed, proper_name),
        synonym=replay(direct, lambda row: variant(row, "synonym")),
        unrelated=replay(direct, unrelated),
    )
    if _fingerprint(model) != stats["fingerprint"]:
        raise ValueError("Transfer probe modified weights")
    return dict(stats=stats, transfer=result)


def check_scores(row, previous=None):
    """Reject incomplete worlds, impossible column counts and baseline replay drift."""
    probes = row["generalization"]
    if set(probes["direct"]) != set(FORMS) or set(probes["composition"]) != set(FORMS) - {"reworded"}:
        raise ValueError("Incomplete generalization probes")
    if set(row["transfer_cpu"]) != {"proper", "proper_composed", "synonym", "unrelated"}:
        raise ValueError("Incomplete transfer controls")
    if "controls_cpu" in row and set(row["controls_cpu"]) != {"intact", "off", "fixed", "identity", "metric"}:
        raise ValueError("Incomplete factor controls")
    for group, results in (probes | {"transfer": row["transfer_cpu"], "controls": row.get("controls_cpu", {})}).items():
        for name, score in results.items():
            ncols = 2 if group == "composition" or name == "proper_composed" else 4
            counts = score["columns"]
            if (
                len(counts) != ncols
                or sum(counts) != score["single"]
                or max(counts) > N
                or not max(0, sum(counts) - (ncols - 1) * N) <= score["strict"] <= min(counts)
            ):
                raise ValueError("Invalid counterfactual counts")
    if previous:
        if row["strict"] != previous["all_four"] or row["pairs"] != {k: v[0] for k, v in previous["pairs"].items()}:
            raise ValueError("Baseline facts failed to reproduce")
        for split, old in (("train", "familiar"), ("development", "held"), ("extra", "novel")):
            if any(previous["devices"][old][k] != v for k, v in row["devices"][split].items()):
                raise ValueError("Baseline actions failed to reproduce")


def check_holdouts(tok, *, extra_words=()):
    """Audit actual token exposure in both regenerated training streams."""
    words = (*NAMES.values(), *PROPER.values(), *SYNONYMS.values(), *extra_words)
    held = {i for word in words for i in tok.encode(" " + word)}
    text = set()
    for i in range(200):
        for a, b in (
            (buttons(i, False), facts(i, False)),
            (probe_rows("mixed16", i, "buttons"), probe_rows("mixed16", i, "facts")),
        ):
            for trial in a:
                text.update(r.text() for r in trial.history)
                text.add(question(trial, bool(i % 2)))
                text.add(" " + trial.correct + "\n")
            for row in b:
                text.update(row.records)
                text.add(row.prompt)
                text.add(" " + row.answer + "\n")
    if any(held.intersection(tok.encode(s)) for s in text):
        raise ValueError("Held-out query token present in training")
    return len(held)


def combine(root, archive, device):
    runs = {}
    for s in SEEDS:
        for arm in ARMS:
            key = f"{s}_{arm}"
            row = json.loads((root / f"{key}.json").read_text())
            if row["device"] != device:
                raise ValueError("Mixed evaluation devices")
            stats = row.pop("stats")
            check(stats, arm, s, archive)
            extra = json.loads((root / f"{key}.transfer").read_text())
            if extra["stats"] != stats:
                raise ValueError("Transfer probe used different weights or data")
            row["transfer_cpu"] = extra["transfer"]
            if arm in FACTOR_ARMS:
                control = json.loads((root / f"{key}.controls").read_text())
                if control["stats"] != stats:
                    raise ValueError("Controls used different weights or data")
                row["controls_cpu"] = control["controls"]
                context = json.loads((root / f"{key}.context").read_text())
                if context["stats"] != stats or context["result"]["histories"] != 2 * N:
                    raise ValueError("Incomplete context replay")
                memory = {k: v["both"] for k, v in context["result"]["answers"].items()}
            else:
                memory = archive["runs"][key]["memory"]
            row["memory_cpu"] = {k: memory[k] for k in ("immediate", "retention", "native")}
            previous = archive["runs"][key] if arm not in FACTOR_ARMS and device == "cuda" else None
            check_scores(row, previous)
            runs[key] = dict(fingerprint=stats["fingerprint"], final_nll=stats["final_nll"], **row)
    if len({r["fingerprint"] for r in runs.values()}) != len(runs):
        raise ValueError("Duplicate checkpoint")
    return dict(
        protocol="baca-v413-1",
        parameters={a: 2004481 if a in FACTOR_ARMS else 1999359 for a in ARMS},
        streams={a: archive["streams"][FACTOR_ARMS.get(a, a)] for a in ARMS},
        schedule={k: archive[k] for k in ("steps", "size", "counts", "counts_order", "loops", "tokenizer")},
        trials_per_seed=dict(facts=N, device_conflicts=192, device_matching=192, fresh_start=START, fresh_worlds=N),
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("mixed", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", choices=SEEDS, type=int, default=SEEDS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--combine", type=Path)
    for option in ("controls", "transfer", "context"):
        action.add_argument("--" + option, dest="screen", action="store_const", const=option)
    parser.set_defaults(screen="json")
    args = parser.parse_args()
    archive = json.loads(Path("reports/bi_liquid_probe_v412.json").read_text())
    tok = load(args.tokenizer)
    if args.combine:
        report = combine(args.root, archive, args.device)
        report["held_out_token_count"] = check_holdouts(tok)
        with args.combine.open("x", encoding="utf8") as out:
            out.write("{\n")
            for key, value in report.items():
                if key != "runs":
                    out.write(f'  "{key}": {json.dumps(value)},\n')
            out.write('  "runs": {\n')
            out.write(",\n".join(f'    "{k}": {json.dumps(v, allow_nan=False)}' for k, v in report["runs"].items()))
            out.write("\n  }\n}\n")
    else:
        sources = {"v412": args.reference, "mixed16": args.mixed}
        args.root.mkdir(parents=True, exist_ok=True)
        for s in args.seeds:
            for arm in args.arms:
                if args.screen in ("controls", "context") and arm not in FACTOR_ARMS:
                    continue
                extension = args.screen
                dest = args.root / f"{s}_{arm}.{extension}"
                if dest.exists():
                    continue
                path = sources.get(arm, args.root) / str(s) / f"{arm}.pt"
                if extension == "context":
                    probe(path, dest, tok, "context")
                    continue
                if extension != "json":
                    result = {"controls": controls, "transfer": transfer}[extension](path, tok, arm, s, archive)
                    with dest.open("x", encoding="utf8") as out:
                        json.dump(result, out, allow_nan=False)
                    print(s, arm, result[extension], flush=True)
                    continue
                result = screen(path, tok, arm, s, archive, args.device)
                with dest.open("x", encoding="utf8") as out:
                    json.dump(dict(device=args.device, **result), out, allow_nan=False)
                print(s, arm, result["strict"], result["generalization"]["direct"], result["devices"], flush=True)
