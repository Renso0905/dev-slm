"""BACA v6.0. A frozen bank and an explicitly separate recurrent prediction path."""

from dataclasses import dataclass
from io import BytesIO

import torch
from torch import nn

from dev_slm.eval.generalization import _fingerprint

from .bundle_v49 import count, load_bundle
from .context_attention import Attentive
from .pass_report import require
from .supplied import TOKENIZER
from .wheel_pool import Alternative, PooledCore
from .wheels import LOOPS

WIDTHS = {"3M": 256, "5M": 3008}
TOTALS = {"3M": 2_883_067, "5M": 4_999_355}


@torch.no_grad()
def widen(core, seed, *, width=WIDTHS["5M"]):
    """Expand the shared update on CPU. New features start with zero contribution."""
    step = core.base.step
    first, last = step[0], step[2]
    n = WIDTHS["3M"]
    require(width > n, "Expected a larger update")
    require(first.out_features == last.in_features == n and first.weight.device.type == "cpu", "Expected CPU baseline")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 6000)
        left = nn.Linear(first.in_features, width)
        right = nn.Linear(width, last.out_features)
    left.weight[:n].copy_(first.weight)
    left.bias[:n].copy_(first.bias)
    right.weight[:, :n].copy_(last.weight)
    right.weight[:, n:].zero_()
    right.bias.copy_(last.bias)
    step[0], step[2] = left.train(core.training), right.train(core.training)


@dataclass
class BACA6:
    memory: nn.Module
    neural: Alternative
    tier: str

    @classmethod
    def build(cls, memory, tier):
        require(tier in WIDTHS, "Unsupported BACA budget")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(memory.seed)
            core = Attentive(PooledCore())
        if tier == "5M":
            widen(core, memory.seed)
        return cls(memory.requires_grad_(False).eval(), Alternative(memory, core).eval(), tier)

    def budget(self):
        require(all(p.requires_grad == k.startswith("core.") for k, p in self.neural.named_parameters()), "Scope drift")
        require(not any(p.requires_grad for p in self.memory.parameters()), "Unprotected memory")
        trained = sum(p.numel() for p in self.neural.core.parameters())
        total = count(self.memory) + trained
        require(total == TOTALS[self.tier], "Budget drift")
        return dict(entries=total, trainable=trained)

    @torch.inference_mode()
    def generate(self, ids, steps):
        """Greedy neural continuation on the explicit text path. Returns only the new IDs."""
        require(
            not self.neural.training and ids.ndim == 2 and ids.size(1) > 0 and steps > 0, "Expected a frozen prompt"
        )
        width = ids.size(1)
        for _ in range(steps):
            hidden = self.neural.forward_hidden(ids, num_loops=LOOPS)[0]
            words = self.neural.embedder.project_logits(hidden[:, -1]).argmax(-1, keepdim=True)
            ids = torch.cat((ids, words), 1)
        return ids[:, width:]

    def metadata(self):
        return dict(
            schema="baca-v6.0",
            seed=self.memory.seed,
            tier=self.tier,
            passes=LOOPS,
            tokenizer=TOKENIZER,
            parent=_fingerprint(self.memory),
            fingerprint=_fingerprint(self.neural),
            **self.budget(),
        )

    def export(self, path, parent_path):
        # Embed the complete verified reader, including tables. Shared layers appear only once.
        payload = dict(meta=self.metadata(), reader=parent_path.read_bytes(), core=self.neural.core.state_dict())
        with path.open("xb") as f:
            torch.save(payload, f)

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        meta = data["meta"]
        memory = load_bundle(BytesIO(data["reader"]), parent=meta["parent"])
        system = cls.build(memory, meta["tier"])
        system.neural.core.load_state_dict(data["core"], strict=True)
        require(system.metadata() == meta, "Wrong v6 snapshot")
        return system
