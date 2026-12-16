"""M11 fixed-evidence tests, branch ablation and optional paired Mode B scoring."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from dev_slm.eval.chain_split import CHOICES
from dev_slm.eval.continuation import checked_record, evaluate, sha
from dev_slm.eval.m10_diagnostics import probe_cue_switching, probe_link_and_channel, select_screened_pools
from dev_slm.eval.memory_ablation import summary
from dev_slm.eval.torch_backend import TorchSlmEvalBackend, load_checkpoint_model
from dev_slm.tokenizer import DevelopmentalTokenizer
from dev_slm.train.continuation import SHARDS


@contextmanager
def ablated(model):
    """For eager evaluation only. Recompute every prefix and KV cache from scratch."""
    if model.training or model.core.scn is None:
        raise ValueError("Expected a frozen M11 model")
    branch = model.core.scn
    try:
        model.core.scn = None
        yield
    finally:
        model.core.scn = branch


class GateTrace:
    """Trace only the final prompt position. Exclude batched choice tails."""

    def __init__(self):
        self.values = []
        self.residuals = []

    @contextmanager
    def observe(self, branch):
        def residual_hook(module, inputs, output):
            if output.shape[0] == 1:
                self.residuals.append(output[0, -1].detach().float().clone())

        def gate_hook(module, inputs, output):
            if output.shape[0] == 1:
                self.values.append(output[0, -1].detach().sigmoid().float())

        handles = []
        try:
            if branch is not None:
                handles.append(branch.register_forward_hook(residual_hook))
                if branch.mode != "dense":
                    handles.append(branch.gate.register_forward_hook(gate_hook))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def summarize(self, loops=8):
        residuals = torch.stack(self.residuals).reshape(-1, loops, self.residuals[0].numel())
        result = {
            "prompts": residuals.shape[0],
            "residual_rms": residuals.square().mean((0, 2)).sqrt().tolist(),
        }
        if self.values:
            gates = torch.stack(self.values).reshape(-1, loops, self.values[0].numel())
            result.update(
                mean_gate=gates.mean((0, 2)).tolist(),
                mean_edge_std_across_prompts=gates.std(dim=0, correction=0).mean(-1).tolist(),
                fraction_above_half=(gates > 0.5).float().mean((0, 2)).tolist(),
            )
        return result


@torch.no_grad()
def diagnostics(run, device):
    path = run / "checkpoint_final.pt"
    model, ckpt = load_checkpoint_model(path, device=device)
    tok = DevelopmentalTokenizer.load(SHARDS / "tokenizer.json")
    fresh = select_screened_pools(tok)["fresh"]
    backend = TorchSlmEvalBackend(model, tok, device=device, eval_loops=8, use_cuda_graph=False, bind_evidence=True)
    result = dict(
        checkpoint=sha(path),
        tokenizer=sha(SHARDS / "tokenizer.json"),
        run=run.name,
        config=ckpt["summary"]["config"],
    )

    def measure():
        data = {}
        for name, probe in (("cue_switching", probe_cue_switching), ("link_switching", probe_link_and_channel)):
            branch = model.core.scn
            trace = GateTrace()
            with trace.observe(branch):
                outputs = probe(backend, fresh_pool=fresh, n_worlds=16, bound_only=True)
            if branch is not None:
                data[name + "_by_loop"] = trace.summarize()
            data[name] = {key: values["m5_bound"] for key, values in outputs.items()}
            print(name, {k: v.get("complete_cue_pairs_full", v.get("complete_groups")) for k, v in data[name].items()})
        return data

    result["intact"] = measure()
    if model.core.scn is not None:
        with ablated(model):
            result["ablated"] = measure()
    return result


def paired_scores(record, reference):
    """Check matched M10b exposures explicitly. Model size may differ by the new branch."""
    if record["protocol"] != reference["protocol"]:
        raise ValueError("Unmatched evaluation protocol")
    a, b = record["training"], reference["training"]
    for field in ("source_sha256", "plan_sha256", "total_tokens_seen"):
        if a[field] != b[field]:
            raise ValueError(f"Unmatched {field}")
    for field in ("seed", "total_steps", "batch_size", "history", "prefix", "target", "memory_policy", "lr"):
        if a["config"][field] != b["config"][field]:
            raise ValueError(f"Unmatched {field}")
    for field in ("mode", "exposure_sha256", "packing_sha256"):
        if a["curriculum"][field] != b["curriculum"][field]:
            raise ValueError(f"Unmatched curriculum {field}")
    return summary(record["rows"], reference["rows"], 42)


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode-b", action="store_true")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--reference-log", type=Path)
    parser.add_argument("--chains", choices=CHOICES, default="all", help="Mode B chains: all, or one half of the split")
    args = parser.parse_args()
    if bool(args.reference_run) != bool(args.reference_log) or (args.reference_run and not args.mode_b):
        parser.error("Pairing requires --mode-b, --reference-run and --reference-log")
    reference = checked_record(args.reference_log, args.reference_run) if args.reference_run else None
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode_b:
        evaluate("candidate", args.run, args.output, args.device, chains=args.chains)
        if reference is not None:
            record = checked_record(args.output / "candidate.json", args.run)
            scores = paired_scores(record, reference)
            comparison = dict(
                scores=scores,
                candidate=record["checkpoint"],
                reference=reference["checkpoint"],
                protocol=record["protocol"],
            )
            (args.output / "paired.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf8")
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    results = diagnostics(args.run, args.device)
    (args.output / "diagnostics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
