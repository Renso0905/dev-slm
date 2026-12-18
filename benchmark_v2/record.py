"""Run only the public-panel fixture or the pinned zero-step model, with an immutable response log."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.memory.library import MemoryManager

from .access import deliver, tokenizer
from .forms import SIX, VERSION, choices, panel
from .reference import reference

INITIAL = "218f60fc70de2ba850da14e090f336efa98aa95334e23f739021c1241d595883"
TENSORS = "ee126b3fb3e63504194f5da51b38b2b08ff06ba70b23728b70e6acd28850619b"
ROOT = Path(__file__).resolve().parents[1]


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def identity(mode, device):
    if mode not in ("reference", "initial") or device not in ("cpu", "cuda"):
        raise ValueError("Public rehearsal only")
    files = [
        ROOT / "configs/phase5m_blueprint.json",
        *sorted((ROOT / "dev_slm").rglob("*.py")),
        *(ROOT / "benchmark_v2" / f"{k}.py" for k in ("forms", "access", "reference", "record")),
    ]
    return dict(
        version=VERSION,
        engine=mode,
        device=device,
        torch=str(torch.__version__),
        checkpoint=INITIAL if mode == "initial" else None,
        assignment=digest([asdict(t) | {"required": sorted(t.required)} for t in panel()]),
        implementation=digest({f.relative_to(ROOT).as_posix(): sha(f) for f in files}),
        tokenizer=TOKENIZER,
        phase6="hold",
        optimizer_steps=0,
    )


def fingerprint(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen(path, device):
    if sha(path) != INITIAL:
        raise ValueError("Only the original zero-step checkpoint is permitted")
    from dev_slm.eval.library_reader import LibraryReader
    from dev_slm.eval.torch_backend import load_checkpoint_model

    model, ck = load_checkpoint_model(path, device=device)
    model.requires_grad_(False)
    if (
        ck["summary"]["steps"] != 0
        or ck["summary"]["total_tokens_seen"] != 0
        or ck["tier"] != "M3-2M-UNIFIED"
        or fingerprint(model) != TENSORS
        or sha(path) != INITIAL
    ):
        raise ValueError("Wrong model or training history")
    return model, LibraryReader


def history(t, previous):
    if t.variant != "restored":
        return ""
    if previous is None or previous["key"] != f"{t.world.number:02}/fixed_library/missing":
        raise ValueError("Repair must follow its missing turn")
    return "Previous request: " + t.question + "\nPrevious reply: " + json.dumps(previous["raw"]) + "\nUser update:"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def capture(t, tok, reader, previous, device):
    sync(device)
    start = time.perf_counter()
    with MemoryManager(tok) as manager:
        d, read = deliver(t, tok, manager, history(t, previous))
        routes = []
        status = "ok"
        try:
            if reader is None:
                raw = reference(d.view)
            else:
                raw, routes = reader.respond(d.view.prompt, manager, read, max_ids=16)
        except TimeoutError:
            raw, status = "", "timeout"
        sync(device)
        committed = time.perf_counter()
        # Only now can the separate ranking diagnostic see the alternatives.
        ranked = None
        if reader is not None and t.variant in SIX and status == "ok":
            opts = choices(t.world)
            scores = reader.rank(d.view.prompt, manager, read, opts)
            if not all(map(math.isfinite, scores)):
                raise ValueError("Invalid ranking")
            ranked = "tie" if scores[0] == scores[1] else opts[int(scores[1] > scores[0])]
        sync(device)
        return dict(
            key=t.key,
            delivery=digest(asdict(d)),
            raw=raw,
            status=status,
            ranked=ranked,
            ids=d.prompt_ids,
            visible=list(d.visible),
            pool=d.tokens,
            calls=d.calls,
            seconds=committed - start,
            diagnostic_seconds=time.perf_counter() - committed,
            route_weights=[list(r["route_probabilities"]) for r in routes],
        )


def log_hash(folder):
    h = hashlib.sha256()
    h.update((folder / "identity.json").read_bytes())
    for f in sorted((folder / "responses").glob("*.json")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def read_prefix(folder, meta, resume_pin):
    turns = panel()
    if not resume_pin or log_hash(folder) != resume_pin or (folder / "identity.json").read_bytes() != encode(meta):
        raise ValueError("Untrusted or changed response log")
    files = sorted((folder / "responses").iterdir())
    if len(files) > len(turns):
        raise ValueError("Unexpected response count")
    result = []
    for i, path in enumerate(files):
        if path.name != f"{i:03}.json" or path.is_symlink():
            raise ValueError("Noncontiguous response log")
        row = json.loads(path.read_bytes())
        if row["key"] != turns[i].key:
            raise ValueError("Mismatched trial")
        result.append(row)
    return result


def publish(path, obj):
    tmp = path.parent.parent / ".response.pending" if path.parent.name == "responses" else path.with_suffix(".pending")
    if path.exists():
        raise FileExistsError(path)
    tmp.write_bytes(encode(obj))
    tmp.replace(path)


@torch.inference_mode()
def run(tokenizer_path, out, checkpoint=None, device="cpu", resume=None):
    tok = tokenizer(tokenizer_path)
    mode = "initial" if checkpoint else "reference"
    meta = identity(mode, device)
    if resume:
        if (out / "complete.json").exists():
            raise ValueError("Already complete")
        rows = read_prefix(out, meta, resume)
    else:
        out.mkdir(parents=True)
        (out / "responses").mkdir()
        publish(out / "identity.json", meta)
        rows = []
    reader = None
    if checkpoint:
        model, adapter = frozen(checkpoint, device)
        reader = adapter(model, tok, loops=8)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    turns = panel()
    start = time.perf_counter()
    for i in range(len(rows), len(turns)):
        row = capture(turns[i], tok, reader, rows[-1] if rows else None, device)
        publish(out / "responses" / f"{i:03}.json", row)
        rows.append(row)
        if (i + 1) % 32 == 0:
            print(i + 1, round(time.perf_counter() - start, 2), log_hash(out), flush=True)
    if checkpoint and (
        sha(checkpoint) != INITIAL
        or fingerprint(model) != TENSORS
        or any(p.grad is not None or p.requires_grad for p in model.parameters())
    ):
        raise ValueError("Frozen boundary violated")
    if identity(mode, device) != meta:
        raise ValueError("Implementation changed")
    done = dict(
        log=log_hash(out),
        count=len(rows),
        resumed=bool(resume),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        unchanged=True,
        steps=0,
    )
    publish(out / "complete.json", done)
    print(done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--initial", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", help="Independently retained SHA-256 of the exact incomplete prefix")
    args = p.parse_args()
    torch.set_num_threads(2)
    run(args.tokenizer, args.out, args.initial, args.device, args.resume)
