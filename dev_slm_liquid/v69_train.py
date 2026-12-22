"""Prospective v6.9 paired rehearsal with a temporary visible-token read."""

import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path

import torch
from torch.nn import functional as F

from dev_slm.eval.generalization import _fingerprint

from .context_attention import make, summarize
from .context_play import extended_stream
from .interaction_eval import audit_rules
from .nextlat_v49 import digest
from .pass_report import require
from .pass_train import save
from .supplied import load
from .v63_matcher import build, optimizer
from .v63_rescue import EVERY, snapshot
from .v65_align import continuations
from .v68b_train import LAST, segment
from .v68j_train import branch, clock, fork
from .v68k_train import locked
from .wheel_pool import Alternative

LOCK = "c45026ffe7b29e86321c03044d44abed55cc089d41cc799184e5c5fed4bc87e7"
PLAN = Path("reports/bi_liquid_v69_plan.json")
ARMS = ("control", "fade")
START = 672


def design():
    return locked(PLAN, LOCK)


def strength(update, start_after=START):
    if update <= start_after or update >= 1920:
        return 0.0
    return 0.75 * min(1.0, (1920 - update) / 384)


def blend(ids, writes, native, alpha):
    """A write is eligible only after its token has been seen."""
    with torch.autocast(ids.device.type, enabled=False):
        masks = continuations(ids)
        next(masks)
        pair = next(masks)
        count = pair.sum(-1, keepdim=True)
        length = torch.arange(1, ids.size(1) + 1, device=ids.device).view(1, -1, 1)
        extra = ((pair @ writes.float()) * length.sqrt() / count.clamp_min(1)).tanh()
        return torch.where(count > 0, torch.lerp(native, extra, alpha), native)


class Fade(Alternative):
    """Training only. Default to continuing the common v6.9 prefix."""

    def __init__(self, model, *, offset=START, start_after=START):
        super().__init__(model, model.core)
        self.update = offset
        self.start_after = start_after

    def forward_hidden(self, ids, *, num_loops, disable=False):
        require(self.training and not disable and self.update < LAST, "Invalid training call")
        self.update += 1
        alpha = strength(self.update, self.start_after)
        if alpha == 0:
            return super().forward_hidden(ids, num_loops=num_loops)
        x = self.prelude(self.embedder.embed(ids), self.rope, is_causal=True)[0]
        core = self.core.base
        window = F.pad(core.input(x), (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
        a, b = core.local(window).chunk(2, -1)
        f = core.norm(F.silu(a) * b)
        writes = core.write(f)
        native = summarize(f, writes, self.core.match, scale=self.core.match_scale())
        c = blend(ids, writes, native, alpha)
        h = f
        for _ in range(num_loops):
            h = core.update(h + core.step(torch.cat((h, f, f * c), -1)))
        out = self.coda(core.output(h), self.rope, is_causal=True)[0]
        return self.final_norm(out), None, num_loops


def prepare(a, spec):
    gen = spec["generator"]
    require(sha256(a.tokenizer.read_bytes()).hexdigest() == gen["tokenizer_sha256"], "Tokenizer drift")
    tok = load(a.tokenizer)
    ready = []
    for pair in spec["pairs"]:
        wheel, _, parent = make(a.root, a.wheels, pair["reader"], "uniform")
        model = build(parent, wheel.core, pair["seed"], "control")
        require(
            _fingerprint(parent) == pair["parent"]
            and _fingerprint(wheel) == pair["wheel"]
            and _fingerprint(model) == pair["start"],
            "Start drift",
        )
        x = extended_stream(tok, pair["stream"], review=True, shuffle=False)
        audit_rules(tok, {"single": x})
        require(
            list(x.shape) == gen["shape"]
            and str(x.dtype) == gen["dtype"]
            and x[:, :, 1:].numel() == gen["targets_per_trajectory"]
            and digest(x) == pair["batches"]
            and digest(x[:START]) == pair["prefix"]
            and digest(x[START:]) == pair["suffix"],
            "Stream drift",
        )
        ready.append((pair, model, parent, x))
    return ready


def prefix(folder, model, x, seed):
    folder.mkdir()
    torch.manual_seed(seed)
    model.cuda()
    opt = optimizer(model.core, "control")
    hashes, losses = {}, {}

    def capture(step, loss):
        hashes[str(step)] = snapshot(model, folder / f"{step}.pt")
        losses[str(step)] = loss

    segment(model, opt, x[:START].cuda(), 0, capture)
    state = opt.state_dict()
    clock(state, START, len(list(model.core.parameters())))
    fp = fork(model, state)
    info = dict(start=0, end=START, batches=digest(x[:START]), child=fp, hashes=hashes, losses=losses)
    save(folder / "verified.json", info)
    return (model, state, (torch.get_rng_state(), torch.cuda.get_rng_state()), fp), info


def validate(pair, nodes):
    require(set(nodes) == {"prefix", *ARMS}, "Incomplete pair")
    for name, info in nodes.items():
        pre = name == "prefix"
        a, b = (0, START) if pre else (START, LAST)
        ages = {str(t) for t in range(a + EVERY, b + 1, EVERY)}
        require(
            info["start"] == a
            and info["end"] == b
            and info["batches"] == pair["prefix" if pre else "suffix"]
            and info["hashes"].keys() == info["losses"].keys() == ages
            and all(isfinite(v) for v in info["losses"].values())
            and info["child"]["model"] == info["hashes"][str(b)],
            "Budget or state drift",
        )
        if not pre:
            require(info["parent"] == nodes["prefix"]["child"], "Fork drift")
    require(nodes["control"]["hashes"]["768"] != nodes["fade"]["hashes"]["768"], "Inactive intervention")


def train_pair(folder, pair, model, parent, x):
    folder.mkdir()
    nodes = {}
    source, nodes["prefix"] = prefix(folder / "prefix", model, x, pair["seed"])
    order = ARMS if pair["first"] == "control" else ARMS[::-1]
    for arm in order:
        start = source if arm == "control" else (Fade(model), *source[1:])
        result, nodes[arm] = branch(folder / arm, start, x[START:], START, None)
        if arm == "fade":
            require(result[0].update == LAST, "Read schedule drift")
        require(_fingerprint(parent) == pair["parent"], "Reader changed")
        print(pair["seed"], arm, "complete", flush=True)
    validate(pair, nodes)
    return nodes


def run(a):
    spec = design()
    ready = prepare(a, spec)
    print("All twelve starts, streams and target budgets verified", flush=True)
    a.out.mkdir(parents=True)
    save(a.out / "plan.json", spec)
    records = {}
    for pair, model, parent, x in ready:
        key = str(pair["seed"])
        records[key] = train_pair(a.out / key, pair, model, parent, x)
        print(key, "matched pair verified", flush=True)
    save(a.out / "verified.json", dict(plan_sha256=LOCK, records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "root", "wheels", "out"):
        parser.add_argument(k, type=Path)
    run(parser.parse_args())
