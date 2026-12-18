"""Training API. Metadata planning must not import Torch or an optimizer."""

from importlib import import_module

_OPT = ("CautiousAdamW", "CooldownEMA", "HybridMuonAdamW", "NorMuon", "WSDSchedule")
__all__ = [*_OPT, "TrainConfig", "build_model_from_tier", "train_loop"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".optim" if name in _OPT else ".trainer", __name__), name)
