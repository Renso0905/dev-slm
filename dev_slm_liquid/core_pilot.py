"""Untrained 5M design candidate. Keep the 256-wide evidence, KV and cache interfaces (#60)."""

import torch
from torch import nn
from torch.nn import functional as F

from dev_slm.model.layers import FastRMSNorm

from .autonomy import policy
from .binding import V418
from .bundle_v49 import ENTRIES
from .model import Unified
from .pass_guard import RANK

WIDTH = 2368
BASE_GUARD = 520_674  # Measured on v5.6. Recheck actual corrections before any larger training run.


class CorePilot(Unified):
    """Add a single shared dense residual to every recurrent step. No production registration."""

    def __init__(self, seed=1701):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            super().__init__("BACA", seed, V418())
            self.extra_norm = FastRMSNorm(256)
            self.gate = nn.Linear(256, WIDTH, bias=False)
            self.up = nn.Linear(256, WIDTH, bias=False)
            self.down = nn.Linear(WIDTH, 256, bias=False)
            self.initial_gain = 0.125
            with torch.no_grad():
                self.embedder.logit_gain.fill_(self.initial_gain)

    def _core_loop_step_cached(self, *args, **kwargs):
        h, kv, conv = super()._core_loop_step_cached(*args, **kwargs)
        x = self.extra_norm(h)
        return h + self.down(F.silu(self.gate(x)) * self.up(x)), kv, conv

    def parameter_groups_for_optim(self):
        muon, decay, other = super().parameter_groups_for_optim()
        return [*muon, self.gate.weight, self.up.weight, self.down.weight], decay, [*other, self.extra_norm.weight]

    def counts(self):
        result = super().counts()
        result["extra_core"] = 3 * WIDTH * 256 + 256
        for key in ("train_total", "inference_total"):
            result[key] += result["extra_core"]
        return result


def estimate():
    with torch.random.fork_rng(devices=[]):
        head = sum(p.numel() for p in policy().parameters())
    extra = 3 * WIDTH * 256 + 256
    guard = BASE_GUARD + 3 * RANK * (WIDTH + 256) + 256
    return dict(base=ENTRIES, extra=extra, guard_estimate=guard, stopping=head, total=ENTRIES + extra + guard + head)
