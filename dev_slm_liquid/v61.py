"""Residual gates and the near-equal-budget Core-only control for the paired v6.1 study."""

from copy import deepcopy
from io import BytesIO

import torch
from torch import nn

from .bundle_v49 import load_bundle
from .pass_report import require
from .v6 import BACA6, widen
from .v6_balanced import SIZES, TIER, UPDATE, Balanced6, BalancedPath
from .wheel_pool import Alternative

# Control A uses the original Balanced6 code and file format.
ARMS = ("balanced", "half", "scalar", "input", "output", "both", "skip", "wide")
WIDE = 4302
SCHEMA = "baca-v6.1"


class Gate(nn.Module):
    """A fixed half, a shared sigmoid, or a sigmoid of the current token's block input."""

    def __init__(self, kind):
        super().__init__()
        if kind == "scalar":
            self.bias = nn.Parameter(torch.zeros(()))
        elif kind == "token":
            self.score = nn.Linear(256, 1)
            nn.init.zeros_(self.score.weight)
            nn.init.zeros_(self.score.bias)
        else:
            require(kind == "half", "Unknown residual gate")
        self.kind = kind

    def forward(self, x):
        if self.kind == "token":
            return self.score(x).float().sigmoid()
        if self.kind == "scalar":
            return self.bias.sigmoid()
        return 0.5


class GatedPath(BalancedPath):
    def __init__(self, memory, core, variant):
        super().__init__(memory, core)
        self.variant = variant
        self.gates = nn.ModuleDict()
        if variant in ("half", "scalar", "input", "both"):
            self.gates["pre"] = Gate("token" if variant in ("input", "both") else variant)
        if variant in ("output", "both"):
            self.gates["post"] = Gate("token")
        if variant == "skip":
            self.gates["bypass"] = nn.ParameterDict({"gamma": nn.Parameter(torch.zeros(()))})

    def adapted(self):
        blocks = super().adapted()
        blocks["gates"] = self.gates
        return blocks

    def transform(self, block, x, name):
        y = block(x, self.rope, is_causal=True)[0]
        if name not in self.gates:
            return y
        return x + self.gates[name](x) * (y - x)

    def forward_hidden(self, ids, *, num_loops, disable=False):
        x = self.prelude(self.embedder.embed(ids), self.rope, is_causal=True)[0]
        x = self.transform(self.input_block, x, "pre")
        y = self.core(x, num_loops, disable)
        if self.variant == "skip":
            y = y + self.gates["bypass"]["gamma"] * x
        y = self.coda(y, self.rope, is_causal=True)[0]
        y = self.transform(self.output_block, y, "post")
        return self.final_norm(y), None, num_loops


class WidePath(Alternative):
    variant = "wide"

    def adapted(self):
        return nn.ModuleDict({"core": self.core})


class Gated6(Balanced6):
    @classmethod
    def expand(cls, small, variant):
        require(variant in ARMS[1:] and small.tier == "3M", "Wrong v6.1 expansion")
        small.budget()
        core = deepcopy(small.neural.core)
        widen(core, small.memory.seed, width=WIDE if variant == "wide" else UPDATE)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(small.memory.seed + 6100)
            if variant == "wide":
                path = WidePath(small.memory, core)
            else:
                path = GatedPath(small.memory, core, variant)
        system = cls(small.memory, path.eval(), TIER)
        system.budget()
        return system

    @classmethod
    def build(cls, memory, variant):
        return cls.expand(BACA6.build(memory, "3M"), variant)

    def sizes(self):
        if self.neural.variant == "wide":
            return {"core": 3_538_158}
        extra = dict(half=0, scalar=1, input=257, output=257, both=514, skip=1)
        return dict(SIZES, gates=extra[self.neural.variant])

    def metadata(self):
        return dict(super().metadata(), schema=SCHEMA, variant=self.neural.variant)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        meta = data["meta"]
        require(meta["schema"] == SCHEMA, "Expected v6.1")
        memory = load_bundle(BytesIO(data["reader"]), parent=meta["parent"])
        system = cls.build(memory, meta["variant"])
        system.neural.adapted().load_state_dict(data["adapted"], strict=True)
        require(system.metadata() == meta, "Wrong v6.1 snapshot")
        return system
