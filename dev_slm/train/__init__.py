"""Training utilities: Muon + AdamW hybrid optimizer, WSD schedule, cooldown EMA, and trainer."""

from __future__ import annotations

from dev_slm.train.optim import CooldownEMA, HybridMuonAdamW, WSDSchedule
from dev_slm.train.trainer import TrainConfig, build_model_from_tier, train_loop

__all__ = [
    "CooldownEMA",
    "HybridMuonAdamW",
    "TrainConfig",
    "WSDSchedule",
    "build_model_from_tier",
    "train_loop",
]
