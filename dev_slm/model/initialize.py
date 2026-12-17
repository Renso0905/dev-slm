"""Create the single unified 2M initialization without reading any model weights or training data."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from dev_slm.config import RECURSIVE_M3_TIERS, estimate_recursive_params
from dev_slm.model.recursive import RecursiveSLM
from dev_slm.tokenizer import CONTROL_TOKENS, DevelopmentalTokenizer

TIER = "M3-2M-UNIFIED"


def initialize(output: Path, seed: int, tokenizer: Path | None = None) -> dict:
    cfg = RECURSIVE_M3_TIERS[TIER]
    summary = {"initialization": "random", "seed": seed, "steps": 0, "total_tokens_seen": 0}
    if tokenizer is not None:
        tok = DevelopmentalTokenizer.load(tokenizer)
        if (
            tok.vocab_size != cfg.vocab_size
            or tok.token_to_id("\n") != 272
            or any(tok.token_to_id(token) != i for i, token in enumerate(CONTROL_TOKENS))
        ):
            raise ValueError("Expected V8K with the blueprint's control IDs and newline")
        summary["tokenizer_sha256"] = hashlib.sha256(tokenizer.read_bytes()).hexdigest()

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = RecursiveSLM(cfg)
    counts = estimate_recursive_params(cfg)
    inference = sum(p.numel() for p in model.inference_parameters())
    total = sum(p.numel() for p in model.parameters())
    if inference != counts["inference_total"] or total != counts["train_total"] or inference >= 2_000_000:
        raise RuntimeError("Unified parameter budget mismatch")
    summary["parameters"] = counts
    state = model.state_dict()
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode())
        digest.update(tensor.numpy().tobytes())
    summary["state_sha256"] = digest.hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save(dict(arch="m3", tier=TIER, model_cfg=asdict(cfg), model_state_dict=state, summary=summary), handle)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/unified_2m/initial.pt"))
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--tokenizer", type=Path, help="Verify the V8K token layout and record its digest")
    args = parser.parse_args()
    print(json.dumps(initialize(args.output, args.seed, args.tokenizer), indent=2))
