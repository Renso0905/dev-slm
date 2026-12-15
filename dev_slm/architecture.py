"""Checkpoint-selected readers shared by evaluation, the workbench and continued training."""

from __future__ import annotations

from dev_slm.eval.recursive_reader import RecursiveReader
from dev_slm.eval.session import SessionReader
from dev_slm.eval.torch_backend import TorchSlmEvalBackend


def build_reader(model, tokenizer, *, session_path=None, policy=None, **kwargs):
    """History is always explicit. A checkpoint alone cannot open a user's journal."""
    policy = policy or getattr(model.cfg, "memory_policy", "legacy")
    if policy not in ("legacy", "m4_m7"):
        raise ValueError(f"Unknown memory policy {policy}")
    if policy == "legacy":
        if session_path is not None:
            raise ValueError("Use the m4_m7 policy for a session")
        return TorchSlmEvalBackend(model, tokenizer, **kwargs)
    kwargs.setdefault("max_calls", getattr(model.cfg, "memory_calls", 4))
    if session_path is None:
        return RecursiveReader(model, tokenizer, **kwargs)
    kwargs.pop("use_cuda_graph", None)
    return SessionReader(model, tokenizer, session_path, **kwargs)
