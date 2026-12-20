"""Optional compressed parameter corrections for a scoped bank session (#60)."""

import argparse
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils import parametrize

from dev_slm.eval.generalization import _fingerprint, tensor_digest

from .bundle_v49 import SEEDS, count
from .pass_train import PHASES, folder, restore, save
from .supplied import load
from .v5_memory import battery
from .v5_train import LIMIT

RANK = 24
_ACTIVE = ContextVar("bank_corrections", default=None)


class Correction(nn.Module):
    """Return the exact trained parameter outside the bank context."""

    def __init__(self, token, parts):
        super().__init__()
        self.token = token
        self.register_buffer("left", parts[0])
        self.register_buffer("right", parts[1] if len(parts) == 2 else None)

    def forward(self, weight):
        if _ACTIVE.get() is not self.token:
            return weight
        delta = self.left if self.right is None else self.left @ self.right
        return weight + delta


def compress(delta, rank=RANK):
    if rank < 1:
        raise ValueError("Expected positive rank")
    if delta.ndim != 2 or delta.numel() <= rank * sum(delta.shape):
        return (delta.clone(),)
    # Exact factorization when the change is confined to at most rank rows or columns.
    # This avoids the roundoff of a singular decomposition on sparse low-rank updates.
    for axis in (0, 1):
        matrix = delta if axis == 0 else delta.T
        rows = matrix.ne(0).any(dim=1).nonzero().flatten()
        if len(rows) <= rank:
            left = matrix.new_zeros((matrix.size(0), rank))
            right = matrix.new_zeros((rank, matrix.size(1)))
            left[rows, torch.arange(len(rows), device=matrix.device)] = 1
            right[: len(rows)] = matrix[rows]
            return (left, right) if axis == 0 else (right.T.contiguous(), left.T.contiguous())
    u, s, v = torch.linalg.svd(delta, full_matrices=False)
    return (u[:, :rank] * s[:rank], v[:rank].contiguous().clone())


def cost(parts):
    return sum(p.numel() for values in parts.values() for p in values)


def _copy_view(module):
    # BACA uses shallow request-local views of the reader, Core and pointer.
    # PyTorch parametrizations disable the pickle fallback of copy.copy.
    view = object.__new__(type(module))
    view.__dict__.update(vars(module))
    return view


@torch.no_grad()
def build(model, parent_weights):
    parts = {}
    for key, weight in model.named_parameters():
        source = parent_weights[key]
        if source.shape != weight.shape or source.dtype != weight.dtype:
            raise ValueError("Mismatched parent weights")
        if not torch.equal(weight, source):
            parts[key] = compress(source - weight)
    return parts


def install(model, parts, entries):
    """Only the deltas and the adapted model are needed after installation."""
    if model.training or hasattr(model, "bank_token") or not parts or entries + cost(parts) > LIMIT:
        raise ValueError("Invalid frozen model, corrections or 3M budget")
    named = dict(model.named_parameters())
    for k, values in parts.items():
        p = named[k]
        if len(values) == 1:
            valid = p.shape == values[0].shape
        elif len(values) == 2 and p.ndim == 2:
            valid = values[0].shape == (p.shape[0], RANK) and values[1].shape == (RANK, p.shape[1])
        else:
            valid = False
        if not valid or any(v.dtype != p.dtype or not v.isfinite().all() for v in values):
            raise ValueError("Invalid correction")
    model.bank_token = object()
    for k, values in parts.items():
        path, _, leaf = k.rpartition(".")
        mod = model.get_submodule(path)
        if parametrize.is_parametrized(mod) and type(mod).__dict__.get("__copy__") is not _copy_view:
            raise ValueError("Unrelated parametrization")
        parametrize.register_parametrization(mod, leaf, Correction(model.bank_token, values))
        # register_parametrization creates a private subclass for this instance.
        type(mod).__copy__ = _copy_view
    return model.eval()


@contextmanager
def bank_mode(model):
    """Cover the entire bank lifecycle, including writes. No query labels or seed-dependent policy."""
    if model.training or torch.is_grad_enabled() or _ACTIVE.get() is not None:
        raise ValueError("One frozen bank session at a time per context")
    token = _ACTIVE.set(model.bank_token)
    try:
        yield model
    finally:
        _ACTIVE.reset(token)


def effective(model, keys):
    return tensor_digest({k: getattr(model.get_submodule(k.rpartition(".")[0]), k.rpartition(".")[2]) for k in keys})


@torch.no_grad()
def study(root, here, seed, arm, tok):
    model = restore(root, here, seed, arm)
    entries = count(model)
    orig = _fingerprint(model)
    keys = list(dict(model.named_parameters()))
    changed = tensor_digest(dict(model.named_parameters()))
    src = json.loads((here / "frozen.json").read_text())["fingerprint"]
    # Map the verified source read-only for offline compression. No second inference model.
    checkpoint = torch.load(root / str(seed) / "v49.pt", weights_only=True, map_location="cpu", mmap=True)
    if checkpoint["fingerprint"] != src or tensor_digest(checkpoint["weights"]) != src:
        raise ValueError("Unverified parent")
    tick = perf_counter()
    parts = build(model, checkpoint["weights"])
    del checkpoint
    install(model, parts, entries)
    setup = perf_counter() - tick
    if effective(model, keys) != changed:
        raise ValueError("Guard changed ordinary weights")
    start = perf_counter()
    with bank_mode(model):
        active = effective(model, keys)
        if active == changed:
            raise ValueError("Inactive guard")
        checks = battery(model, tok)["checks"]
    seconds = perf_counter() - start
    if effective(model, keys) != changed:
        raise ValueError("Guard leaked out of bank scope")
    return dict(
        fingerprint=orig,
        guard=_fingerprint(model),
        bank=active,
        rank=RANK,
        extra=cost(parts),
        entries=entries + cost(parts),
        setup=round(setup, 5),
        seconds=round(seconds, 5),
        checks=checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--arms", nargs="+", choices=["control", "variable"], default=["control", "variable"])
    args = p.parse_args()
    tok = load(args.tokenizer)
    for phase in PHASES:
        for seed in SEEDS:
            here = folder(args.base, phase, seed)
            for arm in args.arms:
                result = study(args.root, here, seed, arm, tok)
                save(here / f"{arm}.guard.json", result)
                print(phase, seed, arm, result["entries"], result["checks"], flush=True)
