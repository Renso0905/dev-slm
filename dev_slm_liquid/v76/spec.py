"""Reallocate refiner width to seven decisions and a recurrent planning state."""

from dataclasses import dataclass

from dev_slm_liquid.v75.spec import Options as BaseOptions
from dev_slm_liquid.v75.spec import Spec as Previous

SCHEMA = "baca-v7.6.0"
HEADS = ("relation", "query", "operation", "decompose", "missing", "hypothesis", "synthesis")
RANK = 48


@dataclass(frozen=True)
class Spec(Previous):
    @property
    def refine_ff(self):
        return max(16, super().refine_ff - 256)

    def ledger(self):
        return dict(**super().ledger(), executive=(1 + len(HEADS)) * 2 * RANK * self.width)


@dataclass(frozen=True)
class Options(BaseOptions):
    neural_control: bool = True
    # Ablate individual learned decisions, retaining the symbolic constraints.
    disabled: tuple[str, ...] = ()
    composition: bool = True
    program_prior: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.program_prior <= 1:
            raise ValueError("Invalid program prior")
        if not set(self.disabled) <= set(HEADS):
            raise ValueError("Unknown decision head")
