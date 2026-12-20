"""Isolated matched continuation of v4.9. Never write to the source export (#60)."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.train.optim import WSDSchedule

from .bundle_v49 import SEEDS, count, load_bundle
from .efficiency import optimizer, vocabulary_loss
from .nextlat_v49 import BATCH, HOLDOUT, LR, STEPS, WIDTH, digest, evaluate, windows
from .study_v4111 import filtered
from .supplied import LOOPS, load

ROWS = BATCH * STEPS


@dataclass(frozen=True)
class Arm:
    columns: bool
    batch: int
    multiplier: float = 1.0
    chunk: int = 4096
    hidden_multiplier: float = 1.0
    scope: str = "all"

    def config(self):
        values = asdict(self)
        if self.scope == "all":
            del values["scope"]
        if self.hidden_multiplier == 1.0:
            del values["hidden_multiplier"]
        return values


ARMS = {
    "control8": Arm(False, 8),
    "column8": Arm(True, 8),
    "control32": Arm(False, 32, 4),
    "column32": Arm(True, 32, 4),
    "column32_fixed": Arm(True, 32),
    "control128": Arm(False, 128, 8),
    "column128": Arm(True, 128, 8),
    "column128_full": Arm(True, 128, 8, 0),
    "reduced32": Arm(True, 32, 4, hidden_multiplier=0.25),
    "reduced64": Arm(True, 64, 8, hidden_multiplier=0.25),
    "reduced128": Arm(True, 128, 16, hidden_multiplier=0.25),
    "gentle32": Arm(True, 32, 4, hidden_multiplier=0.1),
    "gentle128": Arm(True, 128, 16, hidden_multiplier=0.1),
    "control128_linear": Arm(False, 128, 16),
    "control64": Arm(False, 64, 8),
    "sliced64": Arm(True, 64, 8, chunk=2048, hidden_multiplier=0.25),
    "ff32": Arm(True, 32, 4, chunk=1024, scope="ff"),
    "outer32": Arm(True, 32, 4, chunk=1024, scope="outer"),
}


def train(model, rows, arm):
    if rows.shape != (ROWS, WIDTH + 1) or arm.batch <= 0 or ROWS % arm.batch:
        raise ValueError("Expected a whole matched stream")
    device = model.embedder.emb.weight.device
    torch.manual_seed(model.seed)
    model.train()
    steps = ROWS // arm.batch
    schedule = WSDSchedule(steps, max(1, steps // 20), steps // 5)
    opt = optimizer(model, LR * arm.multiplier, columns=arm.columns, scope=arm.scope)
    opt.muon_base_lr *= arm.hidden_multiplier
    rows = rows.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for i, batch in enumerate(rows.split(arm.batch)):
        opt.set_lr_multiplier(schedule.lr_multiplier(i))
        opt.zero_grad()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = model.forward_hidden(batch[:, :-1], num_loops=LOOPS)[0]
            loss = vocabulary_loss(model, hidden, batch[:, 1:], arm.chunk)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            model.exit_gate.clamp_(0, 1)
            model.clamp_null_mem_bias()
        del hidden, loss
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    opt.zero_grad()
    model.eval()
    return dict(
        steps=steps,
        targets=ROWS * WIDTH,
        seconds=round(seconds, 3),
        targets_per_second=round(ROWS * WIDTH / seconds),
        peak_bytes=peak,
    )


def parent(root, seed):
    expected = json.loads(Path("reports/bi_liquid_v4111.json").read_text())["runs"][f"{seed}_coverage"]["fingerprint"]
    model = load_bundle(root / str(seed) / "v49.pt", parent=expected)
    if model.seed != seed:
        raise ValueError("Wrong seed")
    return model, expected


def restore(root, folder, seed, name):
    model, expected = parent(root, seed)
    record = json.loads((folder / f"{name}.json").read_text())
    if (record["initial"], record["arm"], record["seed"], record["config"]) != (
        expected,
        name,
        seed,
        ARMS[name].config(),
    ):
        raise ValueError("Unexpected experiment")
    # Only neural parameters are stored. Always take the tables and cursor from the verified parent.
    weights = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
    if weights.keys() != dict(model.named_parameters()).keys():
        raise ValueError("Invalid neural parameter set")
    model.load_state_dict({**model.state_dict(), **weights}, strict=True)
    if _fingerprint(model) != record["fingerprint"] or count(model) != record["entries"]:
        raise ValueError("Snapshot drift")
    return model


def run(root, out, seed, name, rows, holdout):
    folder = out / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    if any((folder / f"{name}.{ext}").exists() for ext in ("pt", "json")):
        raise FileExistsError("Use fresh experimental outputs")
    model, expected = parent(root, seed)
    model.cuda()
    arm = ARMS[name]
    training = train(model, rows, arm)
    evaluation = evaluate(model, holdout)
    model.cpu()
    record = dict(
        arm=name,
        seed=seed,
        config=arm.config(),
        initial=expected,
        fingerprint=_fingerprint(model),
        entries=count(model),
        training=training,
        evaluation=evaluation,
    )
    with (folder / f"{name}.pt").open("xb") as f:
        torch.save(dict(model.named_parameters()), f)
    with (folder / f"{name}.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
    restore(root, folder, seed, name)
    print(seed, name, training, evaluation, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "root", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", choices=SEEDS, nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    if not args.cache.is_file():
        parser.error("Use the verified v4.1.11 story cache")
    rows, test = windows(*filtered(None, args.cache), load(args.tokenizer), ROWS, HOLDOUT, WIDTH)
    reference = json.loads(Path("reports/bi_liquid_v49_nextlat.json").read_text())["language"]
    if (digest(rows), digest(test)) != (reference["stream"], reference["holdout"]):
        raise ValueError("Continuation data mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        stream=digest(rows),
        holdout=digest(test),
        loops=LOOPS,
        width=WIDTH,
        base_lr=LR,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        runs=[],
    )
    for i, seed in enumerate(args.seeds):
        for name in args.arms if i % 2 == 0 else reversed(args.arms):
            report["runs"].append(run(args.root, args.out, seed, name, rows, test))
    with (args.out / "summary.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
