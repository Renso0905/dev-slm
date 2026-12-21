"""Learn signed read gains and causal similarity weights on frozen v6.5 crossover endpoints."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint, tensor_digest

from .efficiency import vocabulary_loss
from .interaction_train import streams
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v5_report import read
from .v6_train import mix, stories
from .v63_gain import path
from .v64_curriculum import curriculum, pools
from .v64_eval import DEPTH
from .v64_train import PIN_64
from .v65_cross import cells, tag
from .v65_cross_eval import load_remap
from .wheel_pool import Alternative

CROSS = Path("reports/bi_liquid_v65_cross.json")
ARMS = ("gain", "route", "joint")
FOLLOWUP = "suffix"
BRANCHES = ("open", "gated")
FULL, CLOSED = 0.2, 0.4
STEPS = 384
SEED = 6503


def practice(tok, text, train, held):
    # Paired original-order practice with single-axis and agreement rules, plus wheel rehearsal.
    # The exception table, nonadjacent query wheel and evaluation prompts are absent.
    rows = mix(streams(tok, SEED)["agreement"], text)[:STEPS]
    variants, stats = curriculum(tok, rows, SEED, train, held)
    require(stats["remapped_pairs"] * 2 == stats["conditional_pairs"], "Remapping imbalance")
    return variants["remap"], stats


def similarity(x, lag):
    """Compare positions i-lag and j-1-lag. Neither can exceed the current position for j <= i."""
    q = F.pad(x, (0, 0, lag, 0))[:, : x.size(1)]
    k = F.pad(q[:, :-1], (0, 0, 1, 0))
    return q @ k.mT


def continuations(ids):
    """Masks of visible writes following the last one through four tokens."""
    # Row i can use write j only when its matching sequence ends at j-1 and j <= i.
    equal = (ids[:, :, None] == ids[:, None, :]).tril(-1)
    same = equal
    for i in range(4):
        if i:
            same = equal & F.pad(same[:, :-1, :-1], (1, 0, 1, 0))
        yield F.pad(same[:, :, :-1], (1, 0)).float()


def suffix_reads(ids, writes, length, natural, weights):
    """Aggregate writes after earlier occurrences of each suffix, at every position."""
    c = natural
    for mask, (gain, value) in zip(continuations(ids), weights, strict=True):
        count = mask.sum(-1, keepdim=True)
        read = ((mask @ writes) * length.sqrt() / count.clamp_min(1)).tanh()
        c = c + gain * natural * (count > 0) + value * read
    return c


class ConfidenceGate(nn.Module):
    """Use native support for visible pair continuations as a confidence proxy."""

    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled

    def forward(self, p, pair):
        available = pair.any(-1, keepdim=True).float()
        if not self.enabled:
            return available
        support = (p * pair).sum(-1, keepdim=True)
        return available * ((CLOSED - support) / (CLOSED - FULL)).clamp(0, 1)


def signed_branch(ids, writes, length, p, weights, gate):
    delta = torch.zeros_like(writes)
    for n, (mask, weight) in enumerate(zip(continuations(ids), weights, strict=True), 1):
        if n == 2:
            scale = gate(p, mask)
        count = mask.sum(-1, keepdim=True).clamp_min(1)
        delta = delta + weight * ((mask @ writes) * length.sqrt() / count).tanh()
    return scale * delta


class ReadAdapter(nn.Module):
    def __init__(self, arm):
        super().__init__()
        require(arm in (*ARMS, FOLLOWUP, *BRANCHES), "Unknown adapter")
        if arm in BRANCHES:
            self.signed = nn.Parameter(torch.zeros(4))
        if arm == FOLLOWUP:
            self.mix = nn.Parameter(torch.zeros(4, 2))
        if arm in ("gain", "joint"):
            self.gain = nn.Linear(192, 1)
            nn.init.zeros_(self.gain.weight)
            nn.init.zeros_(self.gain.bias)
        if arm in ("route", "joint"):
            self.lags = nn.Parameter(torch.zeros(4))

    def forward(self, x, features, logits):
        if hasattr(self, "lags"):
            z = F.normalize(x.float(), dim=-1)
            for lag, weight in enumerate(self.lags):
                logits = logits + weight * similarity(z, lag)
        scale = torch.ones_like(features[:, :, :1])
        if hasattr(self, "gain"):
            scale = (1 + self.gain(features)).clamp(-2, 2)
        return logits, scale


class AdaptedCore(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        require(core.mode == "depth" and core.channels == 1, "Expected fixed-read scalar Core")
        self.original = core
        self.adapter = ReadAdapter(arm)
        if arm in BRANCHES:
            self.gate = ConfidenceGate(arm == "gated")

    def forward(self, x, loops, disable=False, *, ids=None):
        if disable:
            return self.original(x, loops, disable=True)
        core = self.original.base
        f = self.original.features(x)
        q = F.normalize(self.original.match(f.float()), dim=-1)
        k = F.pad(q[:, :-1], (0, 0, 1, 0))
        logits, gain = self.adapter(x, f, 6 * (q @ k.mT))
        t = x.size(1)
        mask = torch.ones((t, t), dtype=torch.bool, device=x.device).triu(1)
        p = logits.masked_fill(mask, -torch.inf).softmax(-1)
        length = torch.arange(1, t + 1, device=x.device).view(1, t, 1)
        writes = core.write(f).float()
        c = ((p @ writes) * length.sqrt()).tanh() * gain
        if hasattr(self.adapter, "mix"):
            c = suffix_reads(ids, writes, length, c, self.adapter.mix)
        if hasattr(self, "gate"):
            c = c + signed_branch(ids, writes, length, p, self.adapter.signed, self.gate)
        h = f
        for _ in range(loops):
            h = core.update(h + core.step(torch.cat((h, f, f * c), -1)))
        return core.output(h)


class SuffixPath(Alternative):
    """The same gated path with visible input tokens supplied to the auxiliary reads."""

    def __init__(self, base):
        super().__init__(base, base.core)
        self.input_block = base.input_block
        self.output_block = base.output_block
        self.gates = base.gates

    def forward_hidden(self, ids, *, num_loops, disable=False):
        x = self.prelude(self.embedder.embed(ids), self.rope, is_causal=True)[0]
        z = self.input_block(x, self.rope, is_causal=True)[0]
        x = x + self.gates["pre"](x) * (z - x)
        y = self.core(x, num_loops, disable, ids=ids)
        y = self.coda(y, self.rope, is_causal=True)[0]
        y = self.output_block(y, self.rope, is_causal=True)[0]
        return self.final_norm(y), None, num_loops


def adapt(base, arm):
    model = deepcopy(base).requires_grad_(False)
    model.core = AdaptedCore(model.core, arm)
    if arm in (FOLLOWUP, *BRANCHES):
        model = SuffixPath(model)
    return model.eval()


def base_digest(model):
    # Compare the frozen state in the same namespace and order before and after wrapping.
    return tensor_digest(
        {
            k.replace("core.original.", "core."): v
            for k, v in model.state_dict().items()
            if not k.startswith("core.adapter.")
        }
    )


def source(a, init, stream):
    row = read(CROSS)["records"][tag(init, stream)]
    system, fp = load_remap(a, init, stream, stream, row["balanced"]["fingerprint"])
    require(row["remap"]["fingerprint"] == fp, "Wrong crossover endpoint")
    return path(system, 5).eval(), fp


def fit(base, arm, rows):
    expected = _fingerprint(base)
    model = adapt(base, arm).cuda()
    adapter = model.core.adapter
    groups = []
    if hasattr(adapter, "gain"):
        groups.append(dict(params=adapter.gain.parameters(), lr=0.003))
    if hasattr(adapter, "lags"):
        groups.append(dict(params=[adapter.lags], lr=0.08))
    if hasattr(adapter, "mix"):
        groups.append(dict(params=[adapter.mix], lr=0.03))
    if hasattr(adapter, "signed"):
        groups.append(dict(params=[adapter.signed], lr=0.03))
    opt = torch.optim.Adam(groups)
    require({p for p in model.parameters() if p.requires_grad} == set(adapter.parameters()), "Scope drift")
    with torch.no_grad():
        ids = rows[0, :, :-1]
        start = base.cuda().forward_hidden(ids, num_loops=DEPTH)[0]
        require(torch.equal(model.forward_hidden(ids, num_loops=DEPTH)[0], start), "Step zero changed")
        base.cpu()
    losses = []
    for i, row in enumerate(rows, 1):
        opt.zero_grad(set_to_none=True)
        h = model.forward_hidden(row[:, :-1], num_loops=DEPTH)[0]
        loss = vocabulary_loss(model, h, row[:, 1:], 0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if i % 96 == 0:
            print(i, round(torch.stack(losses[-96:]).mean().item(), 5), flush=True)
    model.cpu()
    require(base_digest(model) == expected == _fingerprint(base), "Frozen weights changed")
    state = adapter.state_dict()
    replay = adapt(base, arm)
    replay.core.adapter.load_state_dict(state, strict=True)
    require(_fingerprint(replay) == _fingerprint(model), "Adapter reload drift")
    return state, dict(
        fingerprint=_fingerprint(adapter),
        parameters=sum(p.numel() for p in adapter.parameters()),
        loss=torch.stack(losses).reshape(-1, 96).mean(1).tolist(),
        lags=state["lags"].tolist() if "lags" in state else [],
        mix=state["mix"].tolist() if "mix" in state else [],
        **({"signed": state["signed"].tolist()} if "signed" in state else {}),
    )


def run(a):
    tok = load(a.tokenizer)
    text, _ = stories(tok, a.cache, confirmation=True)
    train, held = pools(tok, text)
    plan = read(PIN_64)
    require(digest(train) == plan["train_pool"] and digest(held) == plan["held_pool"], "Cue pool drift")
    practice_rows, stats = practice(tok, text, train, held)
    manifest = dict(stream=digest(practice_rows), stats=stats, steps=STEPS, seed=SEED)
    if a.suffix:
        require(read(a.dest / "practice.json") == manifest, "Practice drift")
    else:
        a.dest.mkdir(parents=True, exist_ok=False)
        save(a.dest / "practice.json", manifest)
    rows = practice_rows.cuda()
    for init, stream in cells():
        base, fp = source(a, init, stream)
        for arm in (FOLLOWUP,) if a.suffix else ARMS:
            name = f"{tag(init, stream)}.{arm}"
            print("Fitting", name, flush=True)
            state, info = fit(base, arm, rows)
            with (a.dest / f"{name}.pt").open("xb") as out:
                torch.save(state, out)
            save(a.dest / f"{name}.json", dict(source=fp, arm=arm, **info))
            print(name, info, flush=True)
    print("All fits complete", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tokenizer", "cache", "trials", "out", "dest"):
        p.add_argument(key, type=Path)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--suffix", action="store_true")
    run(p.parse_args())
