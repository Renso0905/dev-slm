"""Exploratory replacement recurrent block with a learned causal context bottleneck."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import SEEDS, count
from .nextlat_v49 import digest
from .pass_train import save
from .study_efficiency import parent
from .supplied import load
from .v5_train import LIMIT
from .wheel_train import check_reader, train
from .wheels import stream


class PooledCore(nn.Module):
    """Local multiplicative features, a shared scalar prefix summary and recurrent refinement."""

    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 96), nn.LayerNorm(96))
        self.local = nn.Linear(4 * 96, 2 * 192)
        self.norm = nn.LayerNorm(192)
        self.write = nn.Linear(192, 1, bias=False)
        self.step = nn.Sequential(nn.Linear(3 * 192, 256), nn.SiLU(), nn.Linear(256, 192))
        self.update = nn.LayerNorm(192)
        self.output = nn.Linear(192, 256)

    def forward(self, x, loops, disable=False):
        x = self.input(x)
        # Apply exactly the same causal convolution at every position, irrespective of punctuation.
        window = F.pad(x, (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
        a, b = self.local(window).chunk(2, -1)
        features = self.norm(F.silu(a) * b)
        total = self.write(features).float().cumsum(1)
        length = torch.arange(1, x.size(1) + 1, device=x.device).view(1, -1, 1)
        context = (total * length.rsqrt()).tanh()
        if disable:
            context = torch.zeros_like(context)
        h = features
        for _ in range(loops):
            mixed = torch.cat((h, features, features * context), -1)
            h = self.update(h + self.step(mixed))
        return self.output(h)


class Alternative(nn.Module):
    """Use the original frozen input stack, Coda, normalization and tied vocabulary."""

    def __init__(self, model, core):
        super().__init__()
        self.prelude = model.prelude
        self.embedder = model.embedder
        self.coda = model.coda
        self.rope = model.rope
        self.final_norm = model.final_norm
        self.core = core

    def forward_hidden(self, ids, *, num_loops, disable=False):
        x = self.prelude(self.embedder.embed(ids), self.rope, is_causal=True)[0]
        h = self.core(x, num_loops, disable)
        h = self.coda(h, self.rope, is_causal=True)[0]
        return self.final_norm(h), None, num_loops


def create(model, seed):
    model.requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 713)
        block = PooledCore()
    entries = count(model) + sum(p.numel() for p in block.parameters())
    if entries > LIMIT:
        raise ValueError("Parent and alternate Core exceed 3M")
    return Alternative(model, block).eval(), entries


def run(tokenizer, root, out, extended=False):
    tok = load(tokenizer)
    for s in SEEDS:
        streams = stream(tok, s, extended)
        for arm in streams if s % 2 else reversed(streams):
            model, initial = parent(root, s)
            check_reader(out, s, initial, extended)
            candidate, entries = create(model, s)
            before = _fingerprint(candidate)
            key = f"{s}.long_{arm}" if extended else f"{s}.pool_{arm}"
            print(key, entries, flush=True)
            timing = train(candidate.cuda(), streams[arm].cuda(), steps=len(streams[arm]))
            candidate.cpu()
            if _fingerprint(model) != initial or _fingerprint(candidate) == before:
                raise ValueError("Frozen stack changed or no training")
            with (out / f"{key}.pt").open("xb") as f:
                torch.save(candidate.core.state_dict(), f)
            info = dict(
                seed=s,
                arm=arm,
                initial=initial,
                start=before,
                fingerprint=_fingerprint(candidate),
                entries=entries,
                stream=digest(streams[arm]),
                **timing,
            )
            save(out / f"{key}.json", info)
            print(key, timing, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extended", action="store_true")
    a = p.parse_args()
    run(a.tokenizer, a.root, a.out, a.extended)
