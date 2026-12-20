"""Paired interventions on computation and the supplied-evidence reader (#60)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import fields
from pathlib import Path

import torch

from dev_slm.eval.generalization import _fingerprint
from dev_slm.model.recursive import EncodedEpisodicMemory

from .autonomy import ARMS, Stop, prefill, read
from .bundle_v49 import SEEDS
from .pass_eval import chain, extended
from .pass_guard import bank_mode, build, cost, install
from .pass_train import PHASES, folder, save
from .readout_trace import prepare
from .study_efficiency import parent
from .supplied import load, target
from .supplied_eval import choose
from .v5_memory import battery
from .v5_reader import Reader, worlds

N = 8
START = {"screen": 101000, "confirm": 111000}


class Adaptive(Reader):
    def __init__(self, model, head):
        super().__init__(model, 4)
        self.head = head

    def forward_hidden(self, ids, **kwargs):
        if kwargs.get("past_cache") is not None:
            return super().forward_hidden(ids, **kwargs)
        result = prefill(self.model, ids, stop_when=Stop(self.head), **kwargs)
        self.histogram[result[2]] += len(ids)
        return result


class Split(Reader):
    """Exchange residual gates only at the boundary between prefill and incremental decoding."""

    def __init__(self, prompt, suffix):
        super().__init__(prompt, 8)
        self.suffix = suffix

    def forward_hidden(self, ids, **kwargs):
        if kwargs.get("past_cache") is not None:
            return self.suffix.forward_hidden(ids, **kwargs)
        return super().forward_hidden(ids, **kwargs)


class Plain(Reader):
    """Ordinary episodic attention and pointer, bypassing binding, walk and path readout."""

    def encode_episodic_memory(self, *args, **kwargs):
        mem = self.model.encode_episodic_memory(*args, **kwargs)
        return EncodedEpisodicMemory(**{f.name: getattr(mem, f.name) for f in fields(EncodedEpisodicMemory)})


def intervention(model, key, head):
    view = extended(model)
    if key in ("learned", "learned_no_cursor"):
        if key == "learned_no_cursor":
            del view.cursor
        return Adaptive(view, head)
    if key in ("zero_prompt", "zero_suffix"):
        silent = intervention(model, "zero_core", head)
        if key == "zero_prompt":
            return Split(silent.model, Reader(view, 8))
        return Split(view, silent)
    if key == "plain":
        view._modules = view._modules.copy()
        view.pointer = copy(view.pointer)
        view.pointer._modules = view.pointer._modules.copy()
        del view.pointer.path_gate
        view.pointer.evidence_output = False
        return Plain(view, 8)
    if key == "no_cursor":
        del view.cursor
    elif key in ("zero_core", "entry_only"):
        # Preserve all binding steps while suppressing Core residuals.
        view._parameters = view._parameters.copy()
        gates = torch.zeros_like(model.exit_gate)
        if key == "entry_only":
            gates[0] = model.exit_gate[0].detach()
        view.exit_gate = torch.nn.Parameter(gates, requires_grad=False)
    else:
        return Reader(view, key)
    return Reader(view, 8)


def decode(reader, tok, rows):
    if reader.training or any(r.scope.split != "development" for r in rows):
        raise ValueError("Frozen development prompts only")
    x, events, allow, mem = prepare(reader, tok, rows)
    stop = tok.token_to_id("\n")
    opts = dict(encoded_mem=mem, pointer_features=True)
    h, cache, ran = reader.forward_hidden(x, rows=events, attention_allow_mask=allow, use_cache=True, **opts)
    first = choose(reader, h, mem, stop, 2)
    tokens = x.new_tensor([[a[0]] for a in first])
    h, _, again = reader.forward_hidden(tokens, past_cache=cache, **opts)
    if again != ran:
        raise ValueError("Decode depth changed")
    last = choose(reader, h, mem, stop, 1)
    return [(a[0], len(a) == 1 and b == [stop]) for a, b in zip(first, last, strict=True)]


@torch.inference_mode()
def score(model, tok, head, phase, policies=(4, 8, 12, "route", "learned", "no_cursor", "plain", "zero_core")):
    start = START[phase]
    groups = worlds(start, N)
    groups = {k: groups[k] for k in ("single", "fork")}
    for depth in (5, 6):
        groups[str(depth)] = [chain(i, depth, phase) for i in range(start, start + N)]
    results = {}
    for key in policies:
        panels = {}
        for name, group in groups.items():
            reader = intervention(model, key, head)
            rows = [x for pair in group for x in pair]
            if key in ("learned", "learned_no_cursor"):
                answers = [decode(reader, tok, [x])[0] for x in rows]
            else:
                answers = decode(reader, tok, rows)
            if sum(reader.histogram.values()) != len(rows):
                raise ValueError("Incorrect prompt count")
            first = [a[0] == target(tok, x.answer)[0] for a, x in zip(answers, rows, strict=True)]
            hits = [good and a[1] for good, a in zip(first, answers, strict=True)]
            panels[name] = dict(
                first=sum(first),
                pairs=[i for i in range(N) if all(hits[2 * i : 2 * i + 2])],
                depths=dict(reader.histogram),
            )
        results[str(key)] = panels
    return results


@torch.inference_mode()
def run(job):
    tokenizer, root, here, phase, seed, arm = job
    tok = load(tokenizer)
    model, head, info = read(root, here, seed, arm)
    results = score(model, tok, head, phase)
    if _fingerprint(model) != info["fingerprint"]:
        raise ValueError("Intervention leaked")
    initial, _ = parent(root, seed)
    parts = build(model, initial.state_dict())
    del initial
    total = info["sizes"]["total"] + cost(parts)
    install(model, parts, info["sizes"]["total"])
    with bank_mode(model):
        checks = battery(model, tok)["checks"]
    record = dict(model=info["fingerprint"], policy=info["policy"], panels=results, entries=total, bank=checks)
    save(here / f"{arm}.depth.json", record)
    print(phase, seed, arm, {k: sum(len(p["pairs"]) for p in v.values()) for k, v in results.items()}, flush=True)


def launch(worker):
    p = argparse.ArgumentParser()
    for key in ("tokenizer", "root", "base"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--phases", nargs="+", choices=PHASES, default=PHASES)
    args = p.parse_args()
    jobs = [
        (args.tokenizer, args.root, folder(args.base, ph, s), ph, s, a)
        for ph in args.phases
        for s in SEEDS
        for a in ARMS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(worker, jobs))


if __name__ == "__main__":
    launch(run)
