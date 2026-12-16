"""From-scratch 2M test of M11 pairwise units with every current system on (issue 32).

Each arm and seed runs the full recipe, one GPU job at a time, skipping any step whose output exists:
  pretrain    dev500m_v3_v8k phases A -> B -> C (500M tokens at --scale 1), episodic memory on
  stage2      dev100m_v3_v8k_stage2 (100M tokens at --scale 1), initialized from pretrain
  curriculum  512 steps of cue_diverse_bound continuation from stage2 (M12 query steering off)
  decide      fixed-evidence diagnostics (branch on and off) and Mode B on the decide chains

Commands:
  run      train and evaluate the chosen arms and seeds
  confirm  Mode B on the confirm chains: run once, after the arm decision is final
  collect  write the scorecard, with the decision rule applied
  plan     print the commands without running them

Arms (all M3-2M-V8K except the anchor):
  baseline     every current system, no branch                          1,969,412 parameters
  pairwise50   + M11 pairwise branch over 50% of the feedforward units  1,983,412
  dense50      + equal-parameter plain-MLP branch (the control)          1,983,412
  pairwise100  + pairwise branch over all feedforward units (optional)  1,989,492
  m0           dense transformer anchor, M0-2M-V8K, no memory           1,952,641 (val loss only)

Decision rule (fixed before any result): pairwise50 must beat both baseline and dense50 on a primary
metric by more than twice the pooled seed SD of the two arms. Primary: fixed-evidence complete
answers and the Stage 2 validation loss. Secondary: Mode B decide-chain answers.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PRETRAIN_SHARDS = Path("shards/dev500m_v3_v8k")
PRETRAIN_REF_NLL = Path("shards/dev500m_v3_v8k_ref_nll")
PRETRAIN_STORE = Path("stores/dev500m_v3_v8k_store")
STAGE2_SHARDS = Path("shards/dev100m_v3_v8k_stage2")
STAGE2_STORE = Path("stores/dev100m_v3_v8k_stage2_store")
# The 10M reference recipe: runs/m3_10m_v8k_500m and runs/m3_10m_v8k_stage2_100m.
PRETRAIN_STEPS = 15_259  # 500M tokens at 16 x 2 x 1024 per step
STAGE2_STEPS = 3_052  # 100M tokens
STAGE2_WARMUP, STAGE2_DECAY = 150, 900
CURRICULUM_STEPS = 512

ARMS: dict[str, tuple[str, str, list[str]]] = {
    "baseline": ("m3", "M3-2M-V8K", []),
    "pairwise50": ("m3", "M3-2M-V8K", ["--scn-percent", "50"]),
    "dense50": ("m3", "M3-2M-V8K", ["--scn-percent", "50", "--scn-mode", "dense"]),
    "pairwise100": ("m3", "M3-2M-V8K", ["--scn-percent", "100"]),
    "m0": ("m0", "M0-2M-V8K", []),
}
DEFAULT_ARMS = ("baseline", "pairwise50", "dense50")
SEEDS = (1701, 1702, 1703)
CANDIDATE, CONTROLS = "pairwise50", ("baseline", "dense50")
# (metric, higher is better, primary)
METRICS = (
    ("fixed_evidence_complete", True, True),
    ("stage2_val_loss", False, True),
    ("mode_b_decide", True, False),
)
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")


def run_dir(root: Path, arm: str, seed: int) -> Path:
    return root / arm / f"s{seed}"


def _scaled(steps: int, scale: float) -> int:
    return max(1, round(steps * scale))


def pretrain_cmd(arm: str, seed: int, out: Path, scale: float) -> list[str]:
    arch, tier, extra = ARMS[arm]
    memory = ["--store-dir", str(PRETRAIN_STORE)] if arch == "m3" else []
    return [
        *("-m", "dev_slm.train.trainer", "--shards-dir", str(PRETRAIN_SHARDS), "--out-dir", str(out)),
        *("--arch", arch, "--tier", tier, "--total-steps", str(_scaled(PRETRAIN_STEPS, scale))),
        *("--batch-size", "16", "--grad-accum-steps", "2", "--lr", "1e-3"),
        *("--mem-chunk-size", "128", "--mem-copy-prob", "0.0", "--ref-nll-dir", str(PRETRAIN_REF_NLL)),
        *("--seed", str(seed), "--resume", "--print-progress"),
        *memory,
        *extra,
    ]


def stage2_cmd(arm: str, seed: int, out: Path, source: Path, scale: float) -> list[str]:
    arch, tier, extra = ARMS[arm]
    memory = ["--store-dir", str(STAGE2_STORE)] if arch == "m3" else []
    return [
        *("-m", "dev_slm.train.trainer", "--shards-dir", str(STAGE2_SHARDS), "--out-dir", str(out)),
        *("--arch", arch, "--tier", tier, "--total-steps", str(_scaled(STAGE2_STEPS, scale))),
        *("--warmup-steps", str(_scaled(STAGE2_WARMUP, scale)), "--decay-steps", str(_scaled(STAGE2_DECAY, scale))),
        *("--batch-size", "16", "--grad-accum-steps", "2", "--lr", "3e-4"),
        *("--prefix-lm-prob", "0.25", "--fim-prob", "0.15", "--mem-warmup-frac", "0.0"),
        *("--mem-copy-prob", "0.14", "--mem-chunk-size", "128"),
        *("--init-from-checkpoint", str(source / "checkpoint_final.pt"), "--reset-null-mem-bias"),
        *("--seed", str(seed), "--resume", "--print-progress"),
        *memory,
        *extra,
    ]


def curriculum_cmd(seed: int, out: Path, source: Path, steps: int = CURRICULUM_STEPS) -> list[str]:
    return [
        *("-m", "dev_slm.train.continuation", "--source", str(source), "--curriculum", "cue_diverse_bound"),
        *("--steps", str(steps), "--seed", str(seed), "--output", str(out)),
    ]


def decide_cmd(run: Path, out: Path) -> list[str]:
    return ["-m", "dev_slm.eval.m11", "--run", str(run), "--output", str(out), "--mode-b", "--chains", "decide"]


def confirm_cmd(run: Path, out: Path) -> list[str]:
    code = (
        "from pathlib import Path; from dev_slm.eval.continuation import evaluate; "
        f"Path(r'{out}').mkdir(parents=True, exist_ok=True); "
        f"evaluate('candidate', Path(r'{run}'), Path(r'{out}'), 'cuda', chains='confirm')"
    )
    return ["-c", code]


def steps_for(
    root: Path, arm: str, seed: int, scale: float, curriculum_steps: int = CURRICULUM_STEPS
) -> list[tuple[Path, Path, list[str]]]:
    """(done marker, log file, arguments after the interpreter) for every step of one run."""
    base = run_dir(root, arm, seed)
    pre, st2, cur, dec = base / "pretrain", base / "stage2", base / "curriculum", base / "decide"
    steps = [
        (pre / "checkpoint_final.pt", base / "pretrain.log", pretrain_cmd(arm, seed, pre, scale)),
        (st2 / "checkpoint_final.pt", base / "stage2.log", stage2_cmd(arm, seed, st2, pre, scale)),
    ]
    if ARMS[arm][0] == "m3":  # The memory curriculum and Mode B reader need episodic memory.
        steps += [
            (cur / "checkpoint_final.pt", base / "curriculum.log", curriculum_cmd(seed, cur, st2, curriculum_steps)),
            (dec / "diagnostics.json", base / "decide.log", decide_cmd(cur, dec)),
        ]
    return steps


def _run(args: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] start {log}", flush=True)
    with log.open("a", encoding="utf8") as fp:
        code = subprocess.call([sys.executable, "-B", *args], env=ENV, stdout=fp, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] done  {log} exit={code} {time.time() - start:.0f}s", flush=True)
    if code:
        sys.exit(f"{log} failed")


def run(
    root: Path,
    arms: list[str],
    seeds: list[int],
    scale: float,
    *,
    dry: bool = False,
    curriculum_steps: int = CURRICULUM_STEPS,
) -> None:
    for seed in seeds:  # Seed-major, so a stopped run still leaves complete seeds across arms.
        for arm in arms:
            for done, log, args in steps_for(root, arm, seed, scale, curriculum_steps):
                if done.exists():
                    continue
                if dry:
                    print(shlex.join(["python", "-B", *args]))
                    continue
                folder = done.parent
                # The curriculum and evaluation refuse an existing folder. A crashed one must go by hand.
                if folder.exists() and "-m" in args and args[1] != "dev_slm.train.trainer":
                    sys.exit(f"{folder} exists without {done.name}: inspect it, remove it, then rerun")
                _run(args, log)


def confirm(root: Path, arms: list[str], seeds: list[int]) -> None:
    pending = []
    for seed in seeds:
        for arm in arms:
            if ARMS[arm][0] != "m3":
                continue
            base = run_dir(root, arm, seed)
            if not (base / "decide" / "diagnostics.json").exists():
                sys.exit(f"{base} has no decide results: finish the decide runs first")
            if not (base / "confirm" / "candidate.json").exists():
                pending.append(base)
    for base in pending:
        _run(confirm_cmd(base / "curriculum", base / "confirm"), base / "confirm.log")


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def fixed_evidence(probes: dict[str, Any]) -> dict[str, int]:
    """Complete answers on the M11 fixed-evidence probes: cue pairs plus link-switching groups."""
    cue = probes.get("cue_switching", {})
    link = probes.get("link_switching", {})
    pairs = sum(int(v["complete_cue_pairs_full"]) for v in cue.values())
    groups = sum(int(v["complete_groups"]) for v in link.values())
    derived = sum(int(v["derived_correct"]) for v in cue.values())
    return dict(cue_pairs=pairs, link_groups=groups, complete=pairs + groups, derived_correct=derived)


def mode_b(record: dict[str, Any]) -> dict[str, Any]:
    rows = record["rows"]
    return dict(
        chains=record["protocol"].get("chains", "all"),
        trials=len(rows),
        total=sum(r["correct"] for r in rows),
        mutual=sum(r["correct"] for r in rows if r["kind"] == "mutual"),
        combinatorial=sum(r["correct"] for r in rows if r["kind"] == "combinatorial"),
        passed_rungs=int(record["passed_rungs"]),
    )


def _branch(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    probes = [rec["scn"] for rec in (summary or {}).get("history", []) if rec.get("scn")]
    return probes[-1] if probes else None


def run_metrics(base: Path) -> dict[str, Any]:
    """Everything one arm-seed run has produced so far."""
    out: dict[str, Any] = {}
    for stage in ("pretrain", "stage2", "curriculum"):
        summary = _load(base / stage / "train_summary.json")
        if summary is None:
            continue
        out[stage] = dict(status=summary.get("status"), val_loss=summary.get("val_loss"))
        if stage == "pretrain":
            out["inference_params"] = summary.get("inference_params")
        if stage != "curriculum" and _branch(summary) is not None:
            out[stage]["branch"] = _branch(summary)
    diagnostics = _load(base / "decide" / "diagnostics.json")
    if diagnostics is not None:
        out["fixed_evidence"] = {k: fixed_evidence(diagnostics[k]) for k in ("intact", "ablated") if k in diagnostics}
    for half in ("decide", "confirm"):
        record = _load(base / half / "candidate.json")
        if record is not None:
            out[f"mode_b_{half}"] = mode_b(record)
    return out


def headline(metrics: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    if "fixed_evidence" in metrics:
        values["fixed_evidence_complete"] = metrics["fixed_evidence"]["intact"]["complete"]
    if metrics.get("stage2", {}).get("val_loss") is not None:
        values["stage2_val_loss"] = metrics["stage2"]["val_loss"]
    if "mode_b_decide" in metrics:
        values["mode_b_decide"] = metrics["mode_b_decide"]["total"]
    return values


def spread(values: list[float]) -> dict[str, float]:
    return dict(
        n=len(values),
        mean=statistics.mean(values),
        sd=statistics.stdev(values) if len(values) > 1 else 0.0,
        min=min(values),
        max=max(values),
    )


def compare(candidate: list[float], control: list[float], higher_better: bool) -> dict[str, Any]:
    """The pre-registered test: a mean gain above twice the pooled seed SD of the two arms."""
    if len(candidate) < 2 or len(control) < 2:
        return dict(verdict="pending: needs two seeds per arm")
    gain = statistics.mean(candidate) - statistics.mean(control)
    if not higher_better:
        gain = -gain
    pooled = ((statistics.variance(candidate) + statistics.variance(control)) / 2) ** 0.5
    passed = gain > 2 * pooled
    return dict(gain=gain, pooled_sd=pooled, threshold=2 * pooled, verdict="beats" if passed else "does not beat")


def decide(by_arm: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric, higher, primary in METRICS:
        cand = by_arm.get(CANDIDATE, {}).get(metric, [])
        entry: dict[str, Any] = dict(primary=primary, higher_is_better=higher)
        for control in CONTROLS:
            entry[f"vs_{control}"] = compare(cand, by_arm.get(control, {}).get(metric, []), higher)
        entry["passes"] = all(entry[f"vs_{c}"]["verdict"] == "beats" for c in CONTROLS)
        result[metric] = entry
    primary_pass = [result[m]["passes"] for m, _, p in METRICS if p]
    result["pairwise_supported"] = any(primary_pass)
    return result


def collect(root: Path, arms: list[str], seeds: list[int]) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    by_arm: dict[str, dict[str, list[float]]] = {}
    for arm in arms:
        for seed in seeds:
            base = run_dir(root, arm, seed)
            if not base.exists():
                continue
            metrics = run_metrics(base)
            runs.setdefault(arm, {})[str(seed)] = metrics
            for name, value in headline(metrics).items():
                by_arm.setdefault(arm, {}).setdefault(name, []).append(value)
    arms_summary = {arm: {m: spread(v) for m, v in metrics.items()} for arm, metrics in by_arm.items()}
    return dict(
        protocol=dict(
            root=str(root),
            recipe="pretrain dev500m_v3_v8k A->B->C, Stage 2 dev100m, 512-step cue_diverse_bound; M12 off",
            pretrain_steps=PRETRAIN_STEPS,
            stage2_steps=STAGE2_STEPS,
            curriculum_steps=CURRICULUM_STEPS,
            decision=__doc__.split("Decision rule")[1].strip() if __doc__ else "",
        ),
        runs=runs,
        arms=arms_summary,
        decision=decide(by_arm),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "confirm", "collect", "plan"))
    parser.add_argument("--root", type=Path, default=Path("runs/p2m"))
    parser.add_argument("--arm", choices=sorted(ARMS), action="append", help=f"default {', '.join(DEFAULT_ARMS)}")
    parser.add_argument("--seed", type=int, action="append", help=f"default {', '.join(map(str, SEEDS))}")
    parser.add_argument("--scale", type=float, default=1.0, help="Share of pretrain and Stage 2 steps (pilot 0.2)")
    parser.add_argument("--curriculum-steps", type=int, default=CURRICULUM_STEPS, help="Smoke tests only")
    parser.add_argument("--output", type=Path, help="collect: scorecard path")
    args = parser.parse_args(argv)
    arms, seeds = args.arm or list(DEFAULT_ARMS), args.seed or list(SEEDS)
    if not 0 < args.scale <= 1:
        parser.error("--scale must be in (0, 1]")
    if args.action in ("run", "plan"):
        if args.curriculum_steps < 1:
            parser.error("--curriculum-steps must be positive")
        run(args.root, arms, seeds, args.scale, dry=args.action == "plan", curriculum_steps=args.curriculum_steps)
    elif args.action == "confirm":
        confirm(args.root, arms, seeds)
    else:
        if args.output is None:
            parser.error("collect needs --output")
        result = collect(args.root, arms if args.arm else list(ARMS), seeds)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
