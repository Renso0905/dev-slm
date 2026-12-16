"""M13: seed replication of M12 additive training and the two-seed mechanism screen.

Commands run one GPU job at a time and skip any step whose output already exists.
  seeds      p0 and additive per seed; Mode B with the additive branch removed
  screen     five control conditions on seeds 1702 and 1703, branch removed and active
  calibrate  per-pass RMS of a steering branch's query change, measured like the M12 probe
  collect    write the scorecard from both run roots

Pre-registered screen rule (fixed before any screen result): a condition is settled when both seeds
are near 0 or both near the additive gain; it gets seeds 1704, 1705 and 1701 when it lands about
+15..+35 or its seeds differ by more than about 20 answers. A loss was not anticipated and is
reported as its own outcome.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

REPLICATION_SEEDS = (1702, 1703, 1704, 1705)
SCREEN_SEEDS = (1702, 1703)
ORIGINAL = {"p0": Path("runs/m11_cuefix_1701/p0-eval"), "additive": Path("runs/m12_1701/additive-disabled")}
# Calibrated before the screen with `calibrate`: matches additive M12's mean per-pass query change.
FROZEN_OUT_STD = "0.056"
CONDITIONS = {
    "noise": ["--read-mode", "noise", "--read-ramp"],
    "frozen_random": [
        "--read-mode",
        "additive",
        "--read-freeze",
        "all",
        "--read-out-std",
        FROZEN_OUT_STD,
        "--read-ramp",
    ],
    "frozen_inputs": ["--read-mode", "additive", "--read-freeze", "inputs"],
    "scalar": ["--read-mode", "scalar"],
    "nonzero_init": ["--read-mode", "additive", "--read-out-std", "0.005"],
}
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")


def _run(cmd: list[str], log: Path) -> None:
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start {log}", flush=True)
    with log.open("w", encoding="utf8") as fp:
        code = subprocess.call(cmd, env=ENV, stdout=fp, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] done  {log} exit={code} {time.time() - start:.0f}s", flush=True)
    if code:
        sys.exit(f"{log} failed")


def _train(seed: int, out: Path, extra: list[str]) -> None:
    if (out / "checkpoint_final.pt").exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "dev_slm.train.continuation",
        "--curriculum",
        "cue_diverse_bound",
        "--steps",
        "512",
        "--seed",
        str(seed),
        "--output",
        str(out),
        *extra,
    ]
    _run(cmd, out.parent / f"train-{out.name}.log")


def _evaluate(run: Path, dest: Path, disable_read: bool) -> None:
    if (dest / "candidate.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    code = (
        "from pathlib import Path; from dev_slm.eval.continuation import evaluate; "
        f"evaluate('candidate', Path(r'{run}'), Path(r'{dest}'), 'cuda', disable_read={disable_read})"
    )
    _run([sys.executable, "-B", "-c", code], dest.parent / f"{dest.name}.log")


def run_seeds(root: Path, seeds: tuple[int, ...]) -> None:
    for seed in seeds:
        base = root / f"s{seed}"
        _train(seed, base / "p0", [])
        _evaluate(base / "p0", base / "p0-eval", False)
        _train(seed, base / "additive", ["--read-mode", "additive"])
        _evaluate(base / "additive", base / "additive-disabled", True)


def run_screen(root: Path, seeds_root: Path) -> None:
    for seed in SCREEN_SEEDS:  # test 0: the replication checkpoints with the branch active
        _evaluate(seeds_root / f"s{seed}" / "additive", root / f"s{seed}" / "additive-active", False)
    for name, extra in CONDITIONS.items():
        for seed in SCREEN_SEEDS:
            base = root / f"s{seed}"
            _train(seed, base / name, extra)
            _evaluate(base / name, base / f"{name}-disabled", True)
            if name != "noise":  # the noise control does nothing in eval mode
                _evaluate(base / name, base / f"{name}-active", False)


def calibrate(run: Path, device: torch.device) -> list[float]:
    from dev_slm.eval.m10_diagnostics import select_screened_pools
    from dev_slm.eval.m12 import TASKS, WORLD_SEED, WORLDS, score_worlds
    from dev_slm.eval.torch_backend import load_checkpoint_model
    from dev_slm.tokenizer import DevelopmentalTokenizer
    from dev_slm.train.continuation import SHARDS

    model, _ = load_checkpoint_model(run / "checkpoint_final.pt", device=device)
    model.eval().core.merge_entry_lora_for_inference()
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    rng = random.Random(WORLD_SEED)
    fresh = select_screened_pools(tok)["fresh"]
    worlds = [rng.sample(fresh, 6) for _ in range(WORLDS)]
    trace: list[torch.Tensor] = []
    hook = model.core.read_update.out.register_forward_hook(
        lambda m, a, out: trace.append(out[:, -2].detach().float().tanh().square().mean(dim=-1))
    )
    grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        for task in TASKS:
            score_worlds(model, tok, worlds, task, device)
    finally:
        hook.remove()
        torch.set_grad_enabled(grad)
    return [0.0, *torch.stack([torch.cat(trace[i::7]) for i in range(7)]).mean(1).sqrt().tolist()]


def load_rows(path: Path) -> dict[str, dict] | None:
    record = path / "candidate.json"
    if not record.exists():
        return None
    return {row["trial"]: row for row in json.loads(record.read_text(encoding="utf8"))["rows"]}


def score(rows: dict[str, dict]) -> dict[str, int]:
    def count(keep):
        return sum(r["correct"] for r in rows.values() if keep(r))

    return dict(
        mutual=count(lambda r: r["kind"] == "mutual"),
        combinatorial=count(lambda r: r["kind"] == "combinatorial"),
        hop2=count(lambda r: r["kind"] == "combinatorial" and r["hop"] == 2),
        hop3=count(lambda r: r["kind"] == "combinatorial" and r["hop"] == 3),
        total=count(lambda r: True),
    )


def paired(reference: dict[str, dict], candidate: dict[str, dict]) -> dict[str, int]:
    if reference.keys() != candidate.keys():
        raise ValueError("Mode B trial sets differ")
    wins = sum(candidate[t]["correct"] and not reference[t]["correct"] for t in reference)
    losses = sum(reference[t]["correct"] and not candidate[t]["correct"] for t in reference)
    return dict(wins=int(wins), losses=int(losses))


def verdict(gains: list[int], reference: float) -> str:
    if len(gains) < 2:
        return "pending"
    lo, hi = min(gains), max(gains)
    if hi - lo > 20:
        return "seeds disagree: add seeds"
    if hi <= -15:
        return "clear loss (not a pre-registered category)"
    if lo > -15 and hi < 15:
        return "near 0 (settled)"
    if lo > 35:
        return f"near additive +{reference:.0f} (settled)"
    return "in between: add seeds"


def _spread(values: list[int]) -> dict[str, float]:
    return dict(
        n=len(values), mean=statistics.mean(values), sd=statistics.stdev(values), min=min(values), max=max(values)
    )


def collect(seeds_root: Path, screen_root: Path) -> dict:
    replication, gains = [], []
    pairs = [("1701", ORIGINAL["p0"], ORIGINAL["additive"])]
    pairs += [
        (str(s), seeds_root / f"s{s}" / "p0-eval", seeds_root / f"s{s}" / "additive-disabled")
        for s in REPLICATION_SEEDS
    ]
    pairs.append(("1701 rerun", seeds_root / "s1701" / "p0-eval", seeds_root / "s1701" / "additive-disabled"))
    for label, p0_dir, add_dir in pairs:
        p0, add = load_rows(p0_dir), load_rows(add_dir)
        if p0 is None or add is None:
            continue
        row = dict(seed=label, p0=score(p0), additive_removed=score(add), **paired(p0, add))
        row["gain"] = {k: row["additive_removed"][k] - row["p0"][k] for k in row["p0"]}
        replication.append(row)
        if label != "1701 rerun":
            gains.append(row)
    summary = {}
    if len(gains) > 1:
        summary = dict(
            p0_total=_spread([r["p0"]["total"] for r in gains]),
            additive_removed_total=_spread([r["additive_removed"]["total"] for r in gains]),
            gain={
                k: _spread([r["gain"][k] for r in gains]) for k in ("mutual", "combinatorial", "hop2", "hop3", "total")
            },
        )

    screen, baseline = {}, {}
    for seed in SCREEN_SEEDS:
        p0 = load_rows(seeds_root / f"s{seed}" / "p0-eval")
        if p0 is not None:
            baseline[seed] = p0
    reference = statistics.mean(
        [r["gain"]["total"] for r in replication if r["seed"] in {str(s) for s in SCREEN_SEEDS}] or [0]
    )
    arms = {
        "additive": (seeds_root, "additive-disabled", "additive-active"),
        **{name: (screen_root, f"{name}-disabled", f"{name}-active") for name in CONDITIONS},
    }
    for name, (root, removed_dir, active_dir) in arms.items():
        entry, removed_gains = {}, []
        for seed, p0 in baseline.items():
            removed = load_rows(root / f"s{seed}" / removed_dir)
            active = load_rows((screen_root if name == "additive" else root) / f"s{seed}" / active_dir)
            cell = {}
            for label, rows in (("removed", removed), ("active", active)):
                if rows is not None:
                    cell[label] = dict(
                        score=score(rows), gain=score(rows)["total"] - score(p0)["total"], **paired(p0, rows)
                    )
            if "removed" in cell:
                removed_gains.append(cell["removed"]["gain"])
            entry[str(seed)] = cell
        if name != "additive":
            entry["verdict"] = verdict(removed_gains, reference)
        screen[name] = entry
    return dict(
        protocol=dict(
            mode_b_trials=1452,
            training="Stage 2 continuation, cue_diverse_bound, 512 steps, branch LR x10",
            frozen_out_std=float(FROZEN_OUT_STD),
            screen_seeds=list(SCREEN_SEEDS),
        ),
        replication=replication,
        replication_summary=summary,
        screen=screen,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("seeds", "screen", "calibrate", "collect"))
    parser.add_argument("--seeds-root", type=Path, default=Path("runs/m13_seeds"))
    parser.add_argument("--screen-root", type=Path, default=Path("runs/m13_screen"))
    parser.add_argument("--seed", type=int, action="append", help="seeds for the seeds command")
    parser.add_argument("--run", type=Path, action="append", help="checkpoint directories for calibrate")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "seeds":
        run_seeds(args.seeds_root, tuple(args.seed or REPLICATION_SEEDS))
    elif args.action == "screen":
        run_screen(args.screen_root, args.seeds_root)
    elif args.action == "calibrate":
        for run in args.run or []:
            print(run, json.dumps([round(x, 4) for x in calibrate(run, torch.device("cuda"))]), flush=True)
    else:
        if not args.output:
            parser.error("collect needs --output")
        result = collect(args.seeds_root, args.screen_root)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
