"""Explicitly bounded owner interface. Inspection has no optimization dispatch."""

import argparse
import json
import os
import platform
import random
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dev_slm.data.corpus import PackedCorpus
from dev_slm.data.development_sources import TOKENIZER, sha
from dev_slm.eval.generalization import _fingerprint
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train import development_runtime as rt
from dev_slm.train.development import ENDS, Pilot, atomic, digest, initial
from dev_slm.train.telemetry import start
from dev_slm.train.trainer import build_model_from_tier


def bounded(grant, cursor, invoke, *, guard=lambda u: True):
    if (
        not grant
        or grant.get("decision") != "authorize"
        or type(grant.get("first")) is not int
        or type(grant.get("last")) is not int
    ):
        raise PermissionError("Explicit signed-off range required")
    if not 1 <= grant["first"] <= cursor + 1 <= grant["last"] <= Pilot().updates:
        raise PermissionError("No remaining authorized updates")
    for u in range(cursor + 1, grant["last"] + 1):
        if not guard(u):
            break
        invoke(u)
        cursor = u
        if u in (31, *ENDS):
            break
    return cursor


def export_ema(path, model, ema, state, manifest, plan, *, receipt=None):
    """A fixture has no completion status. Preserve both raw recovery and EMA helper objects."""
    replica = build_model_from_tier("m3", Pilot().tier)
    if asdict(model.cfg) != asdict(replica.cfg):
        raise ValueError("Wrong architecture")
    target = replica.state_dict()
    if not ema.shadow or ema.shadow.keys() != target.keys():
        raise ValueError("Incomplete EMA")
    for name, t in target.items():
        v = ema.shadow[name]
        if v.shape != t.shape or v.dtype != t.dtype or not torch.isfinite(v).all():
            raise ValueError("Invalid shadow " + name)
        t.copy_(v.cpu() if t.is_floating_point() else model.state_dict()[name].cpu())
    u = state["update"]
    if receipt is not None:
        rt.restore(state)
        if (
            u != 3052
            or ema.num_updates != 610
            or state["used"] != list(Pilot().sources.values())
            or receipt["last"] != u
            or receipt["decision"] not in ("authorize", "finalize")
            or receipt["release"] != manifest["release"]
            or receipt["plan"] != plan
            or not manifest.get("approval")
        ):
            raise PermissionError("Not complete")
    summary = dict(
        status="fixture" if receipt is None else "completed",
        steps=u,
        total_tokens_seen=u * 32768,
        tokenizer_sha256=TOKENIZER,
        state_sha256=_fingerprint(replica),
        initial_sha256=rt.INITIAL,
        seed=1701,
        release=manifest["release"],
        plan=plan,
        source_windows=state["used"],
        ema_updates=ema.num_updates,
    )
    payload = dict(arch="m3", tier=Pilot().tier, model_cfg=asdict(replica.cfg), summary=summary)
    if path.exists():
        if not receipt or receipt["decision"] != "finalize":
            raise FileExistsError(path)
        disk = torch.load(path, map_location="cpu", weights_only=True)
        tensors = disk.pop("model_state_dict")
        if (
            disk != payload
            or tensors.keys() != target.keys()
            or any(tensors[k].dtype != v.dtype or not torch.equal(tensors[k], v) for k, v in target.items())
        ):
            raise ValueError("Existing export drift")
        return summary
    # Unique staging files leave a later retry independent of a torn export.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        torch.save(dict(payload, model_state_dict=target), f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    return summary


def environment():
    return dict(
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    )


def revision():
    def git(*a):
        return subprocess.check_output(["git", *a], text=True).strip()

    if git("status", "--porcelain"):
        raise PermissionError("Clean implementation revision required")
    head = git("rev-parse", "HEAD")
    if head != git("rev-parse", "refs/remotes/origin/main"):
        raise PermissionError("Use the integrated revision pinned by the owner")
    return head


def read_owner(path, pin, contract, *, decision="authorize"):
    import hashlib

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise PermissionError("Grant changed")
    data = json.loads(raw)
    if any(data.get(k) != v for k, v in contract.items()) or data.get("decision") != decision:
        raise PermissionError("Wrong scope")
    if any(type(data.get(k)) is not int for k in ("first", "last")) or type(data.get("recover", False)) is not bool:
        raise PermissionError("Invalid approval")
    return data


def finalize(root, grant, runtime, state, counters, identity, contract):
    """Export the trusted final cursor only. This path cannot dispatch an update."""
    u = Pilot().updates
    pointer = root / "latest.json"
    if (
        grant.get("decision") != "finalize"
        or grant.get("first") != u
        or grant.get("last") != u
        or grant.get("resume_sha256") != sha(pointer)
        or sha(root / f"phase-{u}.json") != sha(pointer)
        or json.loads((root / "run_manifest.json").read_bytes())["mode"] != "live"
        or state["update"] != u
        or counters["update"] != u
        or counters["contract"] != digest(contract)
        or counters["weights"] != _fingerprint(runtime[0])
        or counters["revision"] != contract["revision"]
        or (root / "STOP").exists()
    ):
        raise PermissionError("Finalization requires the committed final cursor")
    return export_ema(
        root / "evaluation-ema.pt", runtime[0], runtime[2], state, identity, contract["plan"], receipt=grant
    )


def launch(args):
    root = args.root.resolve()
    directory = args.index.resolve()
    if (
        not root.is_relative_to(Path("runs").resolve())
        or root.is_relative_to(directory)
        or directory.is_relative_to(root)
    ):
        raise ValueError("Separate run directory required")
    if args.action != "inspect" and not (args.owner and args.owner_sha256 and args.approval_sha256):
        raise PermissionError("Owner grant and independent approval required")
    config = Pilot.load()
    tok = DevelopmentalTokenizer.load(directory / "index/tokenizer.json")
    docs = PackedCorpus(directory, tok, approval_sha256=args.approval_sha256)
    if args.action == "inspect":
        _, plan, batches = rt.prepared_update(initial(), tok, docs, args.size)
        return dict(
            updates=0,
            release=docs.digest,
            slots=len(docs.slots),
            first=digest(plan),
            positions=sum(b.stats["physical"] for b in batches),
        )
    identity = docs.identity()
    owner = args.owner.resolve()
    if owner.is_relative_to(directory) or owner.is_relative_to(root):
        raise PermissionError("Out-of-band owner grant required")
    rev = revision()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    ck = args.assets / "checkpoints/unified_2m/initial.pt"
    plan = directory / "audit/confirmation-final.json"
    contract = dict(
        revision=rev,
        release=docs.digest,
        approval=args.approval_sha256,
        config=config.identity,
        config_file=sha(Path("configs/unified_2m_pilot.json")),
        tokenizer=TOKENIZER,
        initial=rt.INITIAL,
        assets=str(args.assets.resolve()),
        plan=sha(plan),
        environment=environment(),
        size=args.size,
        root=str(root),
        index=str(directory),
    )

    finishing = args.action == "finalize"

    def read_grant():
        return read_owner(owner, args.owner_sha256, contract, decision="finalize" if finishing else "authorize")

    grant = read_grant()
    fresh = args.action == "start"
    if fresh:
        if root.exists():
            raise FileExistsError(root)
        cursor = 0
    else:
        if json.loads((root / "contract.json").read_bytes()) != contract:
            raise PermissionError("Run identity drift")
        pointer = root / "latest.json"
        cursor = json.loads(pointer.read_bytes())["update"]
        if grant.get("resume_sha256") != sha(pointer):
            raise PermissionError("Untrusted resume pointer")
    if finishing:
        if not (cursor == grant["first"] == grant["last"] == config.updates):
            raise PermissionError("Wrong finalization scope")
    elif not (grant["first"] <= cursor + 1 <= grant["last"] <= 3052 and grant["first"] >= 1):
        raise PermissionError("Invalid grant range")
    if not finishing and any(
        cursor < stop < grant["first"] or grant["first"] <= stop <= cursor for stop in [31, *ENDS]
    ):
        raise PermissionError("A new owner decision is required after a review boundary")
    random.seed(1701)
    np.random.seed(1701)
    torch.manual_seed(1701)
    runtime = rt.setup(ck, "cuda")
    if fresh:
        root.mkdir(parents=True, exist_ok=False)
        start(root, "live")
        atomic(root / "contract.json", contract)
        state = initial()
        counters = dict(update=0, weights=rt.TENSORS, revision=rev, contract=digest(contract))
        rt.save(root, state, runtime, identity, rev, counters)
    else:
        if (root / "failure.json").exists() and (
            not grant.get("recover") or grant.get("failure_sha256") != sha(root / "failure.json")
        ):
            raise PermissionError("Recovery required")
        state, counters = rt.resume(root, runtime, identity, rev)
        if finishing:
            if read_grant() != grant:
                raise PermissionError("Finalization grant drift")
            result = finalize(root, grant, runtime, state, counters, identity, contract)
            atomic(root / "grants" / (args.owner_sha256 + ".json"), grant)
            if (root / "failure.json").exists():
                (root / "failure.json").rename(root / ("interruption-" + args.owner_sha256 + ".json"))
            return dict(update=cursor, updates=0, export=result["state_sha256"])
        if (root / "failure.json").exists():
            (root / "failure.json").rename(root / ("interruption-" + args.owner_sha256 + ".json"))
    atomic(root / "grants" / (args.owner_sha256 + ".json"), grant)
    files = json.loads((directory / "manifest.json").read_bytes())["files"]

    def stamp():
        return [(f.stat().st_size, f.stat().st_mtime_ns) for f in [directory / k for k in files]]

    pinned = stamp()
    committed_counters = digest(counters)

    def guard(u):
        if (root / "STOP").exists() or (root / "failure.json").exists():
            return False
        if (
            read_grant() != grant
            or revision() != rev
            or digest(counters) != committed_counters
            or pinned != stamp()
            or sha(ck) != rt.INITIAL
            or sha(plan) != contract["plan"]
            or sha(directory / "manifest.json") != docs.digest
            or sha(directory / "reviewed.json") != docs.approval
            or counters["contract"] != digest(contract)
            or counters["update"] != state["update"]
            or state["update"] != u - 1
            or _fingerprint(runtime[0]) != counters["weights"]
        ):
            raise PermissionError("Update fence")
        return True

    def execute(u):
        nonlocal state, counters, committed_counters
        state, counters = rt.advance(
            runtime,
            state,
            tok,
            docs,
            root,
            identity,
            rev,
            counters,
            size=args.size,
            authorization=f"authorize:{config.identity}:{digest(identity)}:{u}",
        )
        committed_counters = digest(counters)
        if u == 3052:
            export_ema(
                root / "evaluation-ema.pt", runtime[0], runtime[2], state, identity, contract["plan"], receipt=grant
            )

    try:
        stop = bounded(grant, cursor, execute, guard=guard)
        if stop != cursor and stop not in rt.SAVES:
            rt.save(root, state, runtime, identity, rev, counters, authorized_stop=True)
    except Exception as exc:
        if not (root / "failure.json").exists():
            atomic(root / "failure.json", dict(update=state["update"], reason=type(exc).__name__))
        raise
    return dict(update=stop, paused=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("inspect", "start", "resume", "finalize"))
    for arg in ("root", "index", "assets", "owner"):
        p.add_argument("--" + arg, type=Path, required=arg in ("root", "index", "assets"))
    p.add_argument("--size", type=int, choices=(4, 8), default=8)
    p.add_argument("--owner-sha256")
    p.add_argument("--approval-sha256")
    print(launch(p.parse_args()))


if __name__ == "__main__":
    main()
