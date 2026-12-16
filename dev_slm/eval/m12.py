"""M12 query steering. Paired Mode B comparisons, cue and link swaps, and frozen ablations."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from dev_slm.eval.continuation import checked_record, evaluate, sha
from dev_slm.eval.cue_fix import read_comparison
from dev_slm.eval.fact_keys import margins, trials
from dev_slm.eval.m10_diagnostics import select_screened_pools, world_bootstrap_ci
from dev_slm.eval.m11 import paired_scores
from dev_slm.eval.m11_sweep import compact_scores
from dev_slm.eval.memory_ablation import summary
from dev_slm.eval.torch_backend import load_checkpoint_model
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import SHARDS

TASKS = ("one", "one_joint", "two", "balanced", "time", "cube_time", "cube_opp")
WORLDS = 128
WORLD_SEED = 84624
ARMS = ("p0", "p50", "additive", "cooperative")


@contextmanager
def intervention(model, condition):
    """Eager only. Keep the trained weights and change one part of the read operation."""
    if model.training:
        raise ValueError("Use frozen checkpoints")
    branch = model.core.read_update
    mode = branch.mode if branch is not None else None
    handle = None
    try:
        if condition == "intact":
            pass
        elif condition == "off" and branch is not None:
            model.core.read_update = None
        elif condition == "no_products" and mode == "cooperative":
            branch.mode = "additive"
        elif condition == "one_step" and branch is not None:
            # The previous update still steers this read. Remove only the stored
            # vector from the following update, retaining ordinary core recurrence.
            handle = branch.register_forward_pre_hook(lambda module, args: (*args[:2], None))
        else:
            raise ValueError("Invalid read intervention")
        yield
    finally:
        if handle is not None:
            handle.remove()
        if branch is not None:
            branch.mode = mode
            model.core.read_update = branch


def conditions(mode):
    if mode == "off":
        return ("intact",)
    return ("intact", "off", "one_step") + (("no_products",) if mode == "cooperative" else ())


def score_worlds(model, tok, words, task, device):
    items = [row for i, w in enumerate(words) for row in trials(task, w, i % 2)]
    batches = defaultdict(list)
    for i, row in enumerate(items):
        batches[len(tok.encode(row.prompt))].append(i)
    delta = np.empty(len(items))
    for indices in batches.values():
        for start in range(0, len(indices), 64):
            idx = indices[start : start + 64]
            batch = [items[i] for i in idx]
            delta[idx] = margins(model, tok, batch, task == "one_joint", device, group_only=True)[0]
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite candidate margins")
    return delta.reshape(len(words), 4)


@torch.no_grad()
def probe(run, device):
    path = run / "checkpoint_final.pt"
    model, _ = load_checkpoint_model(path, device=device)
    model.core.merge_entry_lora_for_inference()
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    fresh = select_screened_pools(tok)["fresh"]
    rng = random.Random(WORLD_SEED)
    worlds = [rng.sample(fresh, 6) for _ in range(WORLDS)]
    results = {}
    trace = []
    branch = model.core.read_update

    def capture(module, args, output):
        # Both candidate scorings contain the same prefix. Position -2 precedes the answer.
        trace.append(output[:, -2].detach().float().tanh().square().mean(dim=-1))

    for condition in conditions(model.cfg.read_mode):
        with intervention(model, condition):
            handle = branch.out.register_forward_hook(capture) if branch is not None and condition == "intact" else None
            try:
                results[condition] = {task: score_worlds(model, tok, worlds, task, device).tolist() for task in TASKS}
            finally:
                if handle is not None:
                    handle.remove()
            print(
                run.name,
                condition,
                {k: int((np.array(v) > 0).all(1).sum()) for k, v in results[condition].items()},
                flush=True,
            )
    rms = []
    if trace:
        # Each call to forward_hidden has seven updates applied on passes 2..8.
        by_step = [torch.cat(trace[i::7]) for i in range(7)]
        if any(len(part) != WORLDS * 4 * 2 * len(TASKS) for part in by_step):
            raise ValueError("Missing query updates")
        rms = [0.0, *torch.stack(by_step).mean(1).sqrt().tolist()]
    return dict(
        checkpoint=sha(path),
        tokenizer=sha(SHARDS / "tokenizer.json"),
        seed=WORLD_SEED,
        worlds=WORLDS,
        read_mode=model.cfg.read_mode,
        query_delta_rms=rms,
        margins=results,
    )


def world_rates(values, cube):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (WORLDS, 4) or not np.isfinite(arr).all():
        raise ValueError("Incomplete or invalid world scores")
    hits = arr > 0
    all_four = hits.all(axis=1)
    pairs = hits.reshape(WORLDS, 2, 2).all(axis=2)
    counts = dict(all_four=int(all_four.sum()), ties=int((arr == 0).sum()))
    if not cube:
        counts["pairs"] = int(pairs.sum())
    return counts, (all_four.astype(float) if cube else pairs.mean(axis=1))


def fixed_comparison(candidate, reference):
    out = {}
    for task in TASKS:
        cube = task.startswith("cube_")
        counts, a = world_rates(candidate[task], cube)
        _, b = world_rates(reference[task], cube)
        diff = world_bootstrap_ci((100 * (a - b)).tolist(), n_resamples=5000)
        out[task] = dict(**counts, delta_pp=diff["mean"], ci95_pp=[diff["ci_low"], diff["ci_high"]])
    return out


def verify(record, data, arm):
    train = record["training"]
    cfg = train["config"]
    expected = arm if arm in ("cooperative", "additive") else "off"
    if cfg.get("read_mode", "off") != expected or data["read_mode"] != expected:
        raise ValueError("Wrong M12 mode")
    if (
        cfg.get("scn_percent", 0) != (50 if arm == "p50" else 0)
        or cfg.get("scn_mode", "dynamic") != "dynamic"
        or cfg.get("wm_rounds", 0)
    ):
        raise ValueError("Wrong control")
    rms = data["query_delta_rms"]
    if expected != "off":
        if len(rms) != 8 or rms[0] != 0 or not all(0 <= x <= 1 for x in rms):
            raise ValueError("Invalid query trace")
    elif rms:
        raise ValueError("Unexpected query trace")
    if expected != "off" and (train["inference_params"] != 9918468 or cfg["read_lr_mult"] != 10):
        raise ValueError("Wrong M12 training budget")
    if cfg["seed"] != 1701 or cfg["total_steps"] != 512 or train["total_tokens_seen"] != 1572864:
        raise ValueError("Wrong exposure")
    if train["curriculum"].get("cue_version") != 2 or train["curriculum"]["mode"] != "bound":
        raise ValueError("Expected corrected curriculum")
    if data["checkpoint"] != record["checkpoint"] or data["tokenizer"] != record["protocol"]["tokenizer"]:
        raise ValueError("Stale probe")
    if data["seed"] != WORLD_SEED or data["worlds"] != WORLDS or set(data["margins"]) != set(conditions(expected)):
        raise ValueError("Mismatched probes")


def common_evidence(root, records):
    """Compare readers on the same final evidence from the corrected M10b checkpoint."""
    by_arm = {}
    counts = {}
    reference = records["p0"]
    for arm in ("additive", "cooperative"):
        data = json.loads((root / f"{arm}-replay.json").read_text(encoding="utf8"))
        off = json.loads((root / f"{arm}-off.json").read_text(encoding="utf8"))
        own = records[arm]
        if data["checkpoint"] != own["checkpoint"] or data["reference"] != reference["checkpoint"]:
            raise ValueError("Stale evidence replay")
        if off["checkpoint"] != own["checkpoint"] or off["off_vs_on"]["combined"]["trials"] != len(own["rows"]):
            raise ValueError("Stale branch ablation")
        changed = sum(a["groups"] != b["groups"] for a, b in zip(own["rows"], reference["rows"], strict=True))
        if changed != data["changed"]:
            raise ValueError("Wrong evidence count")
        by_arm[arm] = data["rows"]
        counts[arm] = dict(
            changed=changed,
            own_evidence_ablation=off,
            vs_baseline=compact_scores(summary(data["rows"], reference["rows"], 42)),
            vs_own=compact_scores(summary(data["rows"], own["rows"], 42)),
        )
    counts["cooperative_vs_additive"] = compact_scores(summary(by_arm["cooperative"], by_arm["additive"], 42))
    return counts


def disabled_comparison(disabled, intact, baseline):
    """A fresh search without steering is separate from the fixed-source replay."""
    if disabled["protocol"] != dict(intact["protocol"], read_update_disabled=True):
        raise ValueError("Incorrect disabled protocol")
    if disabled["checkpoint"] != intact["checkpoint"] or disabled["dense_keys"] != intact["dense_keys"]:
        raise ValueError("Different ablation checkpoint or keys")
    if disabled["active_parameters"] != baseline["training"]["inference_params"]:
        raise ValueError("Expected baseline-sized reader")
    return dict(
        active_parameters=disabled["active_parameters"],
        vs_intact=compact_scores(summary(disabled["rows"], intact["rows"], 42)),
        vs_baseline=compact_scores(summary(disabled["rows"], baseline["rows"], 42)),
    )


def collect(root, controls):
    records, probes, arms = {}, {}, {}
    disabled_runs = {}
    for arm in ARMS:
        base = controls if arm in ("p0", "p50") else root
        record = records[arm] = checked_record(base / f"{arm}-eval" / "candidate.json", base / arm)
        data = probes[arm] = json.loads((root / f"{arm}-probe.json").read_text(encoding="utf8"))
        verify(record, data, arm)
        training = record["training"]
        reference = "additive" if arm == "cooperative" else "p0"
        modes = data["margins"]
        arms[arm] = dict(
            checkpoint=record["checkpoint"],
            parameters=training["inference_params"],
            validation_loss=training["val_loss"],
            train_seconds=training["elapsed_seconds"],
            peak_gb=training["peak_vram_gb"],
            passed_rungs=record["passed_rungs"],
            reference=reference,
            mode_b=compact_scores(paired_scores(record, records[reference])),
            fixed=fixed_comparison(modes["intact"], probes[reference]["margins"]["intact"]),
            query_delta_rms=data["query_delta_rms"],
            reads=read_comparison(record["rows"]),
            intervention_vs_intact={k: fixed_comparison(v, modes["intact"]) for k, v in modes.items() if k != "intact"},
        )
        if arm in ("additive", "cooperative"):
            disabled = disabled_runs[arm] = checked_record(root / f"{arm}-disabled" / "candidate.json", run=root / arm)
            arms[arm]["disabled_full_search"] = disabled_comparison(disabled, record, records["p0"])
    a, b = records["cooperative"]["training"], records["additive"]["training"]
    if a["config"] != dict(b["config"], read_mode="cooperative") or a["initial_val_loss"] != b["initial_val_loss"]:
        raise ValueError("Unmatched M12 runs")
    return dict(
        training_seed=1701,
        targets=a["total_tokens_seen"],
        source_sha256=a["source_sha256"],
        plan_sha256=a["plan_sha256"],
        curriculum=a["curriculum"],
        world_seed=WORLD_SEED,
        worlds=WORLDS,
        arms=arms,
        disabled_cooperative_vs_additive=compact_scores(
            paired_scores(disabled_runs["cooperative"], disabled_runs["additive"])
        ),
        common_evidence=common_evidence(root, records),
        cooperative_vs_p0=compact_scores(paired_scores(records["cooperative"], records["p0"])),
        cooperative_fixed_vs_p0=fixed_comparison(
            probes["cooperative"]["margins"]["intact"], probes["p0"]["margins"]["intact"]
        ),
    )


def export_reader(run, output):
    """Save a new inference checkpoint without the trained query branch. Preserve source provenance."""
    source = run / "checkpoint_final.pt"
    keys = run / "episodic_keys.npz"
    model, checkpoint = load_checkpoint_model(source, device="cpu")
    if model.core.read_update is None or model.cfg.read_mode == "off":
        raise ValueError("Expected an M12 checkpoint")
    origin = dict(
        checkpoint=sha(source),
        dense_keys=sha(keys),
        trained_mode=model.cfg.read_mode,
        trained_parameters=checkpoint["summary"]["inference_params"],
        inference_read_mode="off",
    )
    model.core.read_update = None
    model.cfg = replace(model.cfg, read_mode="off")
    model.cfg.validate()
    checkpoint["model_cfg"] = asdict(model.cfg)
    checkpoint["model_state_dict"] = model.state_dict()
    # Keep the training configuration and history intact. model_cfg controls inference.
    checkpoint["summary"].update(inference_params=sum(p.numel() for p in model.inference_parameters()), export=origin)
    output.mkdir(parents=True, exist_ok=False)
    torch.save(checkpoint, output / "checkpoint_final.pt")
    shutil.copyfile(keys, output / "episodic_keys.npz")
    if sha(output / "episodic_keys.npz") != origin["dense_keys"]:
        raise ValueError("Memory keys changed during export")
    with (output / "train_summary.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(checkpoint["summary"], stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("mode-b", "no-update", "probe", "collect", "export"))
    parser.add_argument("--root", type=Path, default=Path("runs/m12_1701"))
    parser.add_argument("--controls", type=Path, default=Path("runs/m11_cuefix_1701"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        if not args.output or args.arm not in ("cooperative", "additive"):
            parser.error("Use an M12 arm and a new output directory")
        export_reader(args.root / args.arm, args.output)
        return
    if args.action == "collect":
        if not args.output or args.arm:
            parser.error("Use --output for the scorecard and omit --arm")
        result = collect(args.root, args.controls)
        target = args.output
    else:
        if not args.arm or args.output:
            parser.error("Supply --arm and omit --output for individual evaluations")
        run = (args.controls if args.arm in ("p0", "p50") else args.root) / args.arm
        if args.action in ("mode-b", "no-update"):
            if args.arm in ("p0", "p50"):
                parser.error("Reuse the corrected controls")
            disable_read = args.action == "no-update"
            dest = args.root / (f"{args.arm}-disabled" if disable_read else f"{args.arm}-eval")
            dest.mkdir(exist_ok=False)
            evaluate("candidate", run, dest, args.device, disable_read=disable_read)
            return
        target = args.root / f"{args.arm}-probe.json"
        if target.exists():
            raise FileExistsError(target)
        result = probe(run, torch.device(args.device))
    with target.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
