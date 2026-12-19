"""Frozen one-variable interventions at the first answer token of a v4 ownership swap."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from dev_slm.eval.generalization import _fingerprint

from .compare_v4 import restore
from .supplied import LOOPS, inputs, load, mask, target
from .supplied_eval import cases, choose


def prepare(model, tok, examples):
    x, batch, rows = inputs(tok, examples, model.embedder.logit_gain.device)
    prefix = rows[0].prefix
    allow = mask(x.size(1), prefix, x.device)
    visible = model.forward_prelude_hidden(x, attention_allow_mask=allow)[:, :prefix]
    memory = model.encode_episodic_memory(batch, query_ctx=visible.mean(1))
    return x, rows, allow, memory


def read(model, tok, plan, mem, *, trace=False):
    x, rows, allow, _ = plan
    binding = model.cell.binding
    original = binding.step
    passes = []

    def capture(*args):
        result = original(*args)
        passes.append(result[1][:, -1, 32:])
        return result

    with patch.object(binding, "step", capture if trace else original):
        h, _, _ = model.forward_hidden(
            x, rows=rows, attention_allow_mask=allow, encoded_mem=mem, num_loops=LOOPS, use_cache=True,
            pointer_features=True,
        )
    actions = choose(model, h, mem, tok.token_to_id("\n"), 2)
    last = h[:, -1:]
    route, token, _ = model.pointer.scores(last, mem.sources)
    weights = route[:, 0].exp()
    copy = token[:, 0].exp()
    logits = model.embedder.project_logits(model.pointer.generation_features(last))
    mass = weights[:, :1] * logits[:, 0].float().softmax(-1)
    mass.scatter_add_(1, mem.sources.ids, weights[:, 1:2] * copy)
    return actions, mass, weights, copy, passes


@torch.inference_mode()
def trace_readout(model, tok, count=120):
    if model.training or count < 1:
        raise ValueError("Expected a frozen model and positive count")
    before = _fingerprint(model)
    device = model.embedder.logit_gain.device
    base, swap, owners = (cases(k, count) for k in ("base", "binding", "owner"))
    changes, metrics = {}, {}

    def collect(name, values):
        metrics.setdefault(name, []).append(values.detach().float().cpu())

    for start in range(0, count, 24):
        part = slice(start, start + 24)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            plan = prepare(model, tok, base[part])
            mem = plan[-1]
            other = prepare(model, tok, swap[part])
            if not torch.equal(plan[0], other[0]) or plan[1] != other[1]:
                raise ValueError("Swap changed the question")
            alt = other[-1]
            actions, mass, route, copy, passes = read(model, tok, plan, mem, trace=True)
            matrix = mem.evidence.matrix
            collect(
                "matrix_relative_change",
                (matrix - alt.evidence.matrix).flatten(1).norm(dim=1) / matrix.flatten(1).norm(dim=1).clamp_min(1e-8),
            )
            collect("copy_route", route[:, 1])
            top = mass.topk(2, dim=1).values
            collect("single_token_margin", top[:, 0] - top[:, 1])
            for name, intervention in {
                "swap_all": alt,
                "swap_matrix_only": replace(mem, evidence=replace(mem.evidence, matrix=alt.evidence.matrix)),
                "zero_matrix": replace(mem, evidence=replace(mem.evidence, matrix=torch.zeros_like(matrix))),
                "remove_joins": replace(
                    mem, evidence=replace(mem.evidence, links=torch.zeros_like(mem.evidence.links))
                ),
                "swap_copy_sources_only": replace(mem, sources=alt.sources),
            }.items():
                edited, new_mass, *_ = read(model, tok, plan, intervention)
                changes[name] = changes.get(name, 0) + sum(a != b for a, b in zip(actions, edited, strict=True))
                collect(name + "_max_probability_shift", (new_mass - mass).abs().amax(1))

        # Only diagnostics below use target identities. Never pass them to the model.
        def ids(examples):
            return torch.tensor([target(tok, e.answer)[0] for e in examples[part]], device=device)[:, None]

        bridge = (mem.sources.ids == ids(owners)) & mem.evidence.valid
        endpoint = (mem.sources.ids == ids(base)) & mem.evidence.valid
        collect("copy_on_bridge", (copy * bridge).sum(1))
        collect("copy_on_correct_endpoint", (copy * endpoint).sum(1))
        for i, pointer in enumerate(passes, 1):
            collect(f"pass_{i}_bridge_mass", (pointer * bridge).sum(1))
            collect(f"pass_{i}_endpoint_mass", (pointer * endpoint).sum(1))
            collect(f"pass_{i}_common_mass", (pointer * ((mem.evidence.links > 0).sum(-1) >= 2)).sum(1))
    if before != _fingerprint(model):
        raise RuntimeError("Weights changed during tracing")
    return dict(
        worlds=count,
        fingerprint=before,
        first_action_changes=changes,
        means={k: float(torch.cat(v).mean()) for k, v in metrics.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    model, _ = restore(args.folder, "V4", args.device)
    print(json.dumps(trace_readout(model, load(args.tokenizer)), indent=2, allow_nan=False))
