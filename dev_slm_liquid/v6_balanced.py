"""Expand four stages of v6 while retaining the original, shared, protected reader."""

from copy import deepcopy
from io import BytesIO

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.model.layers import TransformerBlock

from .bundle_v49 import count, load_bundle
from .pass_report import require
from .v6 import BACA6, widen
from .wheel_pool import Alternative

TIER = "6M"
UPDATE = 1280
SIZES = dict(vocabulary=811008, input_block=756352, core=1214240, output_block=756352)


class Vocabulary(nn.Module):
    """Add a tied rank-96 term to both directions of the frozen rank-64 vocabulary."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.extra = nn.ModuleDict(dict(table=nn.Embedding(8192, 96), projection=nn.Linear(96, 256, bias=False)))
        nn.init.normal_(self.extra.table.weight, std=96**-0.5)
        nn.init.zeros_(self.extra.projection.weight)

    def embed(self, ids):
        return self.base.embed(ids) + self.extra.projection(self.extra.table(ids))

    def project_logits(self, hidden):
        features = F.linear(hidden, self.extra.projection.weight.T)
        return self.base.project_logits(hidden) + F.linear(features, self.extra.table.weight)


def stage():
    block = TransformerBlock(d_model=256, d_ff=728, n_q_heads=4, n_kv_heads=2)
    # Both residual branches start at identity, with nonzero inputs to their last layers.
    nn.init.zeros_(block.wo.weight)
    nn.init.zeros_(block.w_down.weight)
    return block


class BalancedPath(Alternative):
    def __init__(self, memory, core):
        super().__init__(memory, core)
        self.embedder = Vocabulary(memory.embedder)
        self.input_block = stage()
        self.output_block = stage()

    def adapted(self):
        """Exactly the modules stored outside the reader and updated during the continuation."""
        return nn.ModuleDict(
            dict(
                vocabulary=self.embedder.extra,
                input_block=self.input_block,
                core=self.core,
                output_block=self.output_block,
            )
        )

    def forward_hidden(self, ids, *, num_loops, disable=False):
        x = self.prelude(self.embedder.embed(ids), self.rope, is_causal=True)[0]
        x = self.input_block(x, self.rope, is_causal=True)[0]
        x = self.core(x, num_loops, disable)
        x = self.coda(x, self.rope, is_causal=True)[0]
        x = self.output_block(x, self.rope, is_causal=True)[0]
        return self.final_norm(x), None, num_loops


class Balanced6(BACA6):
    @classmethod
    def expand(cls, small):
        require(small.tier == "3M", "Expected a v6 3M starting point")
        small.budget()
        core = deepcopy(small.neural.core)
        widen(core, small.memory.seed, width=UPDATE)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(small.memory.seed + 6100)
            path = BalancedPath(small.memory, core)
        system = cls(small.memory, path.eval(), TIER)
        system.budget()
        return system

    @classmethod
    def build(cls, memory, tier=TIER):
        require(tier == TIER, "Unsupported balanced tier")
        return cls.expand(BACA6.build(memory, "3M"))

    def sizes(self):
        return SIZES.copy()

    def budget(self):
        adapted = self.neural.adapted()
        sizes = {k: sum(p.numel() for p in block.parameters()) for k, block in adapted.items()}
        protected = set(self.memory.parameters())
        active = set(adapted.parameters())
        require(sizes == self.sizes() and self.tier == TIER, "Balanced budget drift")
        require(not any(p.requires_grad for p in protected), "Unprotected reader")
        require({p for p in self.neural.parameters() if p.requires_grad} == active, "Training scope drift")
        require(set(self.neural.parameters()) <= protected | active, "Uncounted parameters")
        trained = sum(p.numel() for p in active)
        require(trained == sum(sizes.values()), "Duplicated parameters")
        return dict(entries=count(self.memory) + trained, trainable=trained)

    def metadata(self):
        return {**super().metadata(), "schema": "baca-v6-balanced", "stages": self.sizes()}

    def export(self, path, parent_path):
        payload = dict(
            meta=self.metadata(), reader=parent_path.read_bytes(), adapted=self.neural.adapted().state_dict()
        )
        with path.open("xb") as f:
            torch.save(payload, f)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        meta = data["meta"]
        require(meta["schema"] == "baca-v6-balanced", "Expected balanced v6")
        memory = load_bundle(BytesIO(data["reader"]), parent=meta["parent"])
        system = cls.build(memory, meta["tier"])
        system.neural.adapted().load_state_dict(data["adapted"], strict=True)
        require(system.metadata() == meta, "Wrong balanced snapshot")
        return system
