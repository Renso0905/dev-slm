"""Matched contextual reads on the balanced text path. The protected reader stays frozen."""

from copy import deepcopy
from io import BytesIO

import torch
from torch import nn
from torch.nn import functional as F

from .bundle_v49 import load_bundle
from .pass_report import require
from .v6 import BACA6, widen
from .v6_balanced import SIZES, TIER, UPDATE, Balanced6, BalancedPath
from .v61 import GatedPath

WIDTH = 1278
BASE = ("control", "split", "four", "eight", "requery", "depth", "delta")
CANDIDATES = BASE[1:]
ARMS = BASE + tuple(k + "_output" for k in CANDIDATES)
SCHEMA = "baca-v6.2"


def delta_read(q, k, values, log_decay, beta):
    """Parallel causal delta recurrence for short windows. See the serial oracle in the tests."""
    # An innovation at j decays by the product of retention gates from j+1 through i.
    log_product = log_decay.cumsum(1)
    decay = (log_product - log_product.transpose(1, 2)).clamp_max(0).exp().tril()
    # Solve for each new innovation after subtracting what the old state predicts at its key.
    lower = (beta * decay * (k @ k.transpose(1, 2))).tril(-1)
    residuals = torch.linalg.solve_triangular(lower, beta * values, upper=False, unitriangular=True)
    return (decay * (q @ k.transpose(1, 2))) @ residuals


class ContextCore(nn.Module):
    def __init__(self, original, mode):
        super().__init__()
        require(mode in BASE, "Unknown context mode")
        self.mode = mode
        self.base = original.base
        self.match = original.match
        self.channels = {"four": 4, "eight": 8, "delta": 8}.get(mode, 1)
        if mode == "split":
            self.key = deepcopy(self.match)
        if self.channels > 1:
            # Channel zero is the old scalar. The other writes start as exact copies.
            self.extra = nn.Linear(192, self.channels - 1, bias=False)
            with torch.no_grad():
                self.extra.weight.copy_(self.base.write.weight.expand_as(self.extra.weight))
        if mode == "requery":
            self.feedback = nn.Parameter(torch.zeros(32))
        if mode == "delta":
            self.controls = nn.Linear(192, 2)
            nn.init.zeros_(self.controls.weight)
            nn.init.zeros_(self.controls.bias)
            self.mix = 0.0

    def features(self, x):
        core = self.base
        window = F.pad(core.input(x), (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2)
        a, b = core.local(window).chunk(2, -1)
        return core.norm(F.silu(a) * b)

    def forward(self, x, loops, disable=False, *, observe=None, trace=None):
        core = self.base
        f = self.features(x)
        writes = core.write(f)
        if self.channels > 1:
            writes = torch.cat((writes, self.extra(f)), -1)
        t = x.size(1)
        with torch.autocast(x.device.type, enabled=False):
            v = writes.float()
            raw = self.match(f.float())
            q = F.normalize(raw, dim=-1)
            keys = F.normalize(self.key(f.float()), dim=-1) if self.mode == "split" else q
            k = F.pad(keys[:, :-1], (0, 0, 1, 0))
            length = torch.arange(1, t + 1, device=x.device).view(1, t, 1)
            mask = torch.ones((t, t), dtype=torch.bool, device=x.device).triu(1)
            if not disable and self.mode == "delta" and self.mix > 0:
                keep, rate = self.controls(f.float()).chunk(2, -1)
                delta = delta_read(q, k, v, F.logsigmoid(keep + 3), 2 * rate.sigmoid()).tanh()

        h = f
        for depth in range(1, loops + 1):
            if depth == 1 or (self.mode == "requery" and not disable):
                with torch.autocast(x.device.type, enabled=False):
                    if disable:
                        context = (v.cumsum(1) * length.rsqrt()).tanh()
                    elif self.mode == "delta" and self.mix == 1:
                        context = delta
                    else:
                        if depth > 1:
                            q = F.normalize(raw + self.feedback * (self.match(h.float()) - raw), dim=-1)
                        p = (6 * (q @ k.transpose(1, 2))).masked_fill(mask, -torch.inf).softmax(-1)
                        if trace is not None:
                            trace(depth, p)
                        context = ((p @ v) * length.sqrt()).tanh()
                        if self.mode == "delta" and self.mix > 0:
                            context = torch.lerp(context, delta, self.mix)
                    if self.channels > 1:
                        context = context.repeat_interleave(192 // self.channels, dim=-1)
            h = core.update(h + core.step(torch.cat((h, f, f * context), -1)))
            if observe is not None and depth >= 2 and observe(depth, core.output(h)):
                break
        return core.output(h)


class Context6(Balanced6):
    @classmethod
    def expand(cls, small, variant):
        require(variant in ARMS and small.tier == "3M", "Wrong v6.2 expansion")
        small.budget()
        mode = variant.removesuffix("_output")
        original = deepcopy(small.neural.core)
        widen(original, small.memory.seed, width=WIDTH)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(small.memory.seed + 6100)
            if variant.endswith("_output"):
                path = GatedPath(small.memory, original, "output")
            else:
                path = BalancedPath(small.memory, original)
            path.core = ContextCore(original, mode)
        system = cls(small.memory, path.eval(), TIER)
        system.budget()
        return system

    @classmethod
    def build(cls, memory, variant):
        return cls.expand(BACA6.build(memory, "3M"), variant)

    def sizes(self):
        sizes = SIZES.copy()
        extra = dict(control=0, split=6144, four=576, eight=1344, requery=32, depth=0, delta=1730)
        sizes["core"] += (WIDTH - UPDATE) * 769 + extra[self.neural.core.mode]
        if isinstance(self.neural, GatedPath):
            sizes["gates"] = 257
        return sizes

    def metadata(self):
        mode = self.neural.core.mode
        variant = mode + ("_output" if isinstance(self.neural, GatedPath) else "")
        return dict(super().metadata(), schema=SCHEMA, variant=variant, width=WIDTH)

    def export(self, path, parent_path):
        core = self.neural.core
        require(core.mode != "delta" or core.mix == 1, "Incomplete delta transition")
        super().export(path, parent_path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        meta = data["meta"]
        require(meta["schema"] == SCHEMA, "Expected v6.2")
        memory = load_bundle(BytesIO(data["reader"]), parent=meta["parent"])
        system = cls.build(memory, meta["variant"])
        system.neural.adapted().load_state_dict(data["adapted"], strict=True)
        if system.neural.core.mode == "delta":
            system.neural.core.mix = 1.0
        require(system.metadata() == meta, "Wrong v6.2 snapshot")
        return system
