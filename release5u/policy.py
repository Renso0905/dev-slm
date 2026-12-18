"""The owner grant, independent decision and integrated release are distinct trust boundaries."""

import os

import torch

from curriculum5q.allocation import ROOT, check
from dev_slm.data.development_sources import sha
from dev_slm.train import pilot
from dev_slm.train.development import ENDS, digest
from readiness5t.boundary import strict
from readiness5t.contract import code, read

from .activation import PIN
from .image import parent

CONFIG = ROOT / "configs/phase5u.json"


def policy():
    check(sha(CONFIG) == PIN, "Unreviewed policy")
    return read(CONFIG)


def issued():
    cfg = policy()
    if (
        cfg["phase6"] != "authorized"
        or cfg["training_authorized"] is not True
        or not (cfg["release_sha256"] and cfg["review_sha256"])
    ):
        raise PermissionError("Phase 6 on hold. No issued ten-source release or independent decision.")
    return cfg


def runtime_code():
    return {
        name: digest(
            {
                k: v
                for k, v in code(ROOT / name).items()
                if name != "release5u"
                or k not in {"activation.py", "audit.py", "scan.py", "challenge.py", "report.py", "rehearse.py"}
            }
        )
        for name in ("release5u", "readiness5t", "tools/experience5l")
    }


def scope():
    c = parent()
    cfg = policy()
    check(
        cfg["assessment"] == "development_only"
        and not cfg["benchmark_feedback"]
        and not cfg["private_generation"]
        and not cfg["reservation"]
        and cfg["width"] == c["width"] == 8
        and cfg["retention"] == dict(baseline=1024, screen=64, drop_pp=5),
        "Invalid assessment or execution policy",
    )
    return dict(
        schema="unified-ten-stack.1",
        parent=digest(c),
        image=cfg["image"],
        monitor=c["monitor"],
        tensors=c["tensors"],
        initial=c["initial"],
        tokenizer=c["tokenizer"],
        package=c["package"],
        pilot=c["pilot"],
        allocation=c["allocation"],
        plan=c["evaluation_plan"],
        benchmark=c["benchmark"],
        windows=c["windows"],
        width=8,
        deterministic=c["deterministic"],
        retention=cfg["retention"],
        implementation=runtime_code(),
    )


def configure(contract):
    check(
        not torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "Start a fresh deterministic CUDA process",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    strict(contract)


def decision(cfg, stack, manifest, review):
    expected = dict(schema="unified-ten-release.1", stack=stack, owner_decisions=cfg["owner_decisions"])
    check(digest(manifest) == digest(expected), "Incomplete release")
    check(
        review
        == dict(
            schema="unified-ten-review.1",
            release=cfg["release_sha256"],
            decision="approved",
            scope=cfg["review_scope"],
            plan=stack["plan"],
        ),
        "Incomplete review",
    )


def authorize(args):
    cfg = issued()
    stack = scope()
    revision = pilot.revision()
    root = args.root.resolve()
    image = args.image.resolve()

    def separate(a, b):
        return not a.is_relative_to(b) and not b.is_relative_to(a)

    paths = [p.resolve() for p in (args.release, args.review, args.owner)]
    check(
        root.parent == (ROOT / "runs").resolve()
        and not args.root.is_symlink()
        and separate(root, image)
        and separate(root, args.ck.resolve())
        and separate(root, args.tokenizer.resolve())
        and len(set(paths)) == 3
        and all(separate(p, root) and separate(p, image) for p in paths)
        and sha(paths[0]) == cfg["release_sha256"]
        and sha(paths[1]) == cfg["review_sha256"]
        and sha(args.ck) == stack["initial"]
        and sha(args.tokenizer) == stack["tokenizer"]
        and sha(image / "image.json") == stack["image"],
        "Untrusted approval or assets",
    )
    decision(cfg, stack, read(paths[0]), read(paths[1]))
    contract = dict(
        stack,
        mode="production",
        policy=PIN,
        root=str(root),
        directory=str(image),
        revision=revision,
        release=cfg["release_sha256"],
        approval=cfg["review_sha256"],
        environment=pilot.environment(),
    )
    grant = pilot.read_owner(
        paths[2], args.owner_sha256, contract, decision="finalize" if args.action == "finalize" else "authorize"
    )
    check(grant.get("decisions") == cfg["owner_decisions"], "Missing owner decisions")
    return contract, grant


def bounds(grant, cursor, action, pointer):
    if action == "finalize":
        check(grant["decision"] == "finalize" and grant["first"] == grant["last"] == cursor == 3052, "Final boundary")
    else:
        check(
            action in ("start", "resume")
            and grant["decision"] == "authorize"
            and grant["first"] == cursor + 1 <= grant["last"] <= 3052
            and not any(cursor < stop < grant["last"] for stop in [31, *ENDS]),
            "Grant crosses review boundary",
        )
    if action == "start":
        check(cursor == 0 and pointer is None and grant.get("resume_sha256") is None, "Fresh run required")
    else:
        check(pointer and grant.get("resume_sha256") == pointer, "Untrusted recovery pin")
